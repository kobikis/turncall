"""Text-only LLM completion service.

Reuses the existing LLMConfig from AgentConfig to generate
text completions. Supports OpenAI, Ollama, BYOM (custom
OpenAI-compatible endpoints), Anthropic, OpenRouter, Bedrock, Google and
xAI (Grok).

This is a separate dispatch from the voice pipeline: it speaks raw HTTP rather
than building Pipecat services, so every provider needs an implementation in
both places. See ADR-0016.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger

from turncall.adapters.http_client import get_http_client
from turncall.domain.models import AWSConfig, LLMConfig
from turncall.domain.providers import account_for
from turncall.orchestrator.deepgram_llm_config import mip_opt_out
from turncall.services.credentials import Credentials, current
from turncall.services.llm_models import resolve_llm_model

# Runs one tool and returns its result as a string. Owns its own errors —
# a failure comes back as text for the model to react to, never as an
# exception, so one bad webhook can't sink the whole reply.
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[str]]

# Text has no turn-taking pressure, so nothing naturally ends a tool loop.
_MAX_TOOL_ROUNDS = 5


@dataclass(frozen=True)
class TurnUpdate:
    """The system prompt and tools a turn's next round runs on: what a
    `load_skill` in an earlier round changed (#430)."""

    system_prompt: str
    tools: list[dict[str, Any]]


# Asked after every round of tool calls, so a tool that changed what the model
# is given (a skill load) reaches the next round. Omitted: every round runs on
# what the turn began with.
TurnRefresh = Callable[[], TurnUpdate]


def _with_system(messages: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    """`messages` with the first system message's content `prompt` — the
    agent's prompt; a system message from the session's history stays."""
    out = list(messages)
    for i, m in enumerate(out):
        if m.get("role") == "system":
            out[i] = {**m, "content": prompt}
            return out
    return [{"role": "system", "content": prompt}, *out] if prompt else out


def _system_parts(messages: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in messages if m.get("role") == "system"]


def _set(body: dict[str, Any], key: str, value: Any) -> None:
    """`body[key] = value`, or no such key for an empty one."""
    if value:
        body[key] = value
    else:
        body.pop(key, None)


@dataclass(frozen=True)
class CompletionResult:
    """Result of a text completion."""

    text: str
    total_tokens: int


def _resolve_api_key(config: LLMConfig, credentials: Credentials) -> str:
    """Agent inline key, then the project's credential, then the platform's —
    the same order a voice call resolves in (ADR-0020)."""
    if config.provider == "custom_openai":
        # No account: the endpoint is the agent's own. The platform OpenAI key
        # was always the fallback here and still is; a project's is not sent to
        # an arbitrary base_url.
        return config.api_key or credentials.platform.get("openai", "")
    account = account_for(config.provider)
    if account is None:
        return config.api_key or ""
    return credentials.api_key(account, config.api_key)


def _resolve_base_url(config: LLMConfig) -> str:
    """Resolve the base URL for the LLM provider."""
    if config.provider == "deepgram":
        # Never the agent's base_url either: the key is the Deepgram account's.
        return "https://api.deepgram.com/v1"
    if config.provider == "xai":
        # Never the agent's base_url (a 422 at the API, but a stored or inline
        # config is not re-read through it): the key is the xAI account's.
        return "https://api.x.ai/v1"
    if config.base_url:
        return config.base_url.rstrip("/")
    if config.provider == "ollama":
        return "http://localhost:11434/v1"
    if config.provider == "openrouter":
        return "https://openrouter.ai/api/v1"
    return "https://api.openai.com/v1"


def _anthropic_text(blocks: list[dict[str, Any]]) -> str:
    """Join the text blocks of a Messages response.

    Not `content[0]["text"]`: a reply that leads with a thinking or tool_use
    block would raise KeyError, and tool use makes that the normal case.
    """
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


def _anthropic_system(parts: list[str]) -> list[dict[str, Any]] | None:
    """One cached block, as the voice path sends it (#374): the breakpoint
    caches the tools and the system prompt for the turn's tool rounds and the
    session's next message."""
    if not parts:
        return None
    return [
        {
            "type": "text",
            "text": "\n\n".join(parts),
            "cache_control": {"type": "ephemeral"},
        }
    ]


def _anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "input_schema": t.get("parameters") or {"type": "object", "properties": {}},
        }
        for t in tools or []
    ]


async def _complete_text_anthropic(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    api_key: str,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolExecutor | None = None,
    refresh: TurnRefresh | None = None,
) -> CompletionResult:
    """Generate a text completion via the Anthropic Messages API.

    Tools use `input_schema` rather than `parameters`, and results go back as
    tool_result content blocks on a user turn rather than a `tool` role.
    """
    # Separate system messages from conversation messages
    system_parts: list[str] = []
    conversation: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            system_parts.append(msg["content"])
        else:
            conversation.append(msg)

    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": config.model,
        "messages": conversation,
        "max_tokens": config.max_tokens,
    }
    _set(body, "system", _anthropic_system(system_parts))
    _set(body, "tools", _anthropic_tools(tools))

    client = get_http_client()
    total_tokens = 0

    async def _round() -> list[dict[str, Any]]:
        nonlocal total_tokens
        response = await client.post(url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        # input_tokens is net of the cache, so the cached prefix is added back.
        total_tokens += sum(
            usage.get(k) or 0
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        )
        return data.get("content", [])

    for _ in range(_MAX_TOOL_ROUNDS):
        blocks = await _round()
        calls = (
            [b for b in blocks if b.get("type") == "tool_use"] if execute_tool else []
        )
        if not calls:
            return CompletionResult(
                text=_anthropic_text(blocks), total_tokens=total_tokens
            )

        # The whole content array goes back, thinking and text blocks included.
        body["messages"].append({"role": "assistant", "content": blocks})
        results = await _run_calls(
            execute_tool,
            [(c.get("name", ""), c.get("input") or {}) for c in calls],
        )
        body["messages"].append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call.get("id", ""),
                        "content": result,
                    }
                    for call, result in zip(calls, results, strict=True)
                ],
            }
        )
        if refresh is not None:
            update = refresh()
            prompted = _with_system(messages, update.system_prompt)
            _set(body, "system", _anthropic_system(_system_parts(prompted)))
            _set(body, "tools", _anthropic_tools(update.tools))

    logger.warning(
        "chat_tool_rounds_exhausted", model=config.model, rounds=_MAX_TOOL_ROUNDS
    )
    body.pop("tools", None)
    return CompletionResult(
        text=_anthropic_text(await _round()), total_tokens=total_tokens
    )


def _bedrock_system(parts: list[str]) -> list[dict[str, Any]] | None:
    return [{"text": "\n\n".join(parts)}] if parts else None


def _bedrock_tools(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not tools:
        return None
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "inputSchema": {
                        "json": t.get("parameters")
                        or {"type": "object", "properties": {}}
                    },
                }
            }
            for t in tools
        ]
    }


async def _complete_text_bedrock(
    config: LLMConfig,
    aws: AWSConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolExecutor | None = None,
    refresh: TurnRefresh | None = None,
) -> CompletionResult:
    """Generate a text completion via the Bedrock converse API (ADR-0016).

    Converse wraps each tool in a `toolSpec` and each result in a `toolResult`
    content block; the schema goes under `inputSchema.json`. Shapes taken from
    botocore's own service model rather than prose docs.
    """
    import boto3

    from turncall.services.aws_credentials import resolve_aws_credentials
    from turncall.services.bedrock_models import is_anthropic_model

    credentials = resolve_aws_credentials(aws)

    # converse() takes system prompts out of band, like the Anthropic path.
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    conversation: list[dict[str, Any]] = [
        {"role": m["role"], "content": [{"text": m["content"]}]}
        for m in messages
        if m.get("role") != "system"
    ]

    inference_config: dict[str, Any] = {"maxTokens": config.max_tokens}
    # Claude on Bedrock gets no temperature, matching _complete_text_anthropic
    # and the voice path: current models reject it outright. Every other vendor
    # Bedrock fronts still takes one.
    if not is_anthropic_model(config.model):
        inference_config["temperature"] = config.temperature

    kwargs: dict[str, Any] = {
        "modelId": config.model,
        "messages": conversation,
        "inferenceConfig": inference_config,
    }
    _set(kwargs, "system", _bedrock_system(system_parts))
    if config.extra:
        kwargs["additionalModelRequestFields"] = config.extra
    _set(kwargs, "toolConfig", _bedrock_tools(tools))

    # One client for the whole exchange rather than one per round.
    client = boto3.client(
        "bedrock-runtime",
        region_name=credentials.region,
        aws_access_key_id=credentials.access_key_id,
        aws_secret_access_key=credentials.secret_access_key,
        aws_session_token=credentials.session_token,
    )
    total_tokens = 0

    async def _round() -> dict[str, Any]:
        nonlocal total_tokens
        try:
            # boto3 is synchronous; keep it off the event loop.
            response = await asyncio.to_thread(lambda: client.converse(**kwargs))
        except Exception as exc:
            # Bedrock availability is region-specific and the raw error names
            # neither side of the pair that failed. ADR-0016.
            msg = (
                f"Bedrock converse failed for model {config.model!r} in region "
                f"{credentials.region!r}: {exc}"
            )
            raise RuntimeError(msg) from exc

        total_tokens += response.get("usage", {}).get("totalTokens", 0)
        return response["output"]["message"]

    def _text(message: dict[str, Any]) -> str:
        return "".join(b["text"] for b in message.get("content", []) if "text" in b)

    for _ in range(_MAX_TOOL_ROUNDS):
        message = await _round()
        blocks = message.get("content", [])
        calls = [b["toolUse"] for b in blocks if "toolUse" in b] if execute_tool else []
        if not calls:
            return CompletionResult(text=_text(message), total_tokens=total_tokens)

        kwargs["messages"].append(message)
        results = await _run_calls(
            execute_tool,
            [(c.get("name", ""), c.get("input") or {}) for c in calls],
        )
        kwargs["messages"].append(
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": call.get("toolUseId", ""),
                            "content": [{"text": result}],
                        }
                    }
                    for call, result in zip(calls, results, strict=True)
                ],
            }
        )
        if refresh is not None:
            update = refresh()
            prompted = _with_system(messages, update.system_prompt)
            _set(kwargs, "system", _bedrock_system(_system_parts(prompted)))
            _set(kwargs, "toolConfig", _bedrock_tools(update.tools))

    logger.warning(
        "chat_tool_rounds_exhausted", model=config.model, rounds=_MAX_TOOL_ROUNDS
    )
    kwargs.pop("toolConfig", None)
    return CompletionResult(text=_text(await _round()), total_tokens=total_tokens)


_GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def _gemini_content(data: dict[str, Any]) -> dict[str, Any]:
    """The model's turn. A prompt the safety filter blocks has no candidates —
    an empty reply rather than a KeyError that loses the whole message."""
    candidates = data.get("candidates") or [{}]
    if not data.get("candidates"):
        logger.warning(
            "gemini_no_candidates",
            block_reason=(data.get("promptFeedback") or {}).get("blockReason"),
        )
    return candidates[0].get("content") or {"role": "model", "parts": []}


def _gemini_text(content: dict[str, Any]) -> str:
    """Join the reply's text parts, leaving out the model's own thoughts."""
    return "".join(
        p.get("text", "") for p in content.get("parts", []) if not p.get("thought")
    )


def _gemini_response(call: dict[str, Any], result: str) -> dict[str, Any]:
    """One `functionResponse` part. The id only when the call carried one."""
    response: dict[str, Any] = {
        "name": call.get("name", ""),
        "response": {"output": result},
    }
    if call.get("id"):
        response["id"] = call["id"]
    return {"functionResponse": response}


def _gemini_system(parts: list[str]) -> dict[str, Any] | None:
    return {"parts": [{"text": "\n\n".join(parts)}]} if parts else None


def _gemini_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "functionDeclarations": [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parametersJsonSchema": t.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                for t in tools
            ]
        }
    ]


async def _complete_text_google(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    api_key: str,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolExecutor | None = None,
    refresh: TurnRefresh | None = None,
) -> CompletionResult:
    """Generate a text completion via Gemini's generateContent (#205).

    The assistant role is `model` and the system prompt goes out of band.
    Tools are declared with `parametersJsonSchema` — the JSON Schema the other
    dialects take — because `parameters` is an OpenAPI subset that rejects
    `additionalProperties`. The model's turn goes back exactly as it came:
    Gemini 3 signs its function calls (`thoughtSignature`) and refuses a
    follow-up that drops the signature.
    """
    from turncall.services.gemini_models import takes_temperature

    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    generation: dict[str, Any] = {"maxOutputTokens": config.max_tokens}
    if takes_temperature(config.model):
        generation["temperature"] = config.temperature
    # Last, as on the voice path: how a Gemini 3 agent sets a temperature or
    # a thinking level anyway.
    generation.update(config.extra)
    body: dict[str, Any] = {
        "contents": [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") != "system"
        ],
        "generationConfig": generation,
    }
    _set(body, "systemInstruction", _gemini_system(system_parts))
    _set(body, "tools", _gemini_tools(tools))

    url = _GEMINI_URL.format(model=config.model.removeprefix("models/"))
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    client = get_http_client()
    total_tokens = 0

    async def _round() -> dict[str, Any]:
        nonlocal total_tokens
        response = await client.post(url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        data = response.json()
        total_tokens += data.get("usageMetadata", {}).get("totalTokenCount", 0)
        return _gemini_content(data)

    for _ in range(_MAX_TOOL_ROUNDS):
        content = await _round()
        parts = content.get("parts", [])
        calls = (
            [p["functionCall"] for p in parts if "functionCall" in p]
            if execute_tool
            else []
        )
        if not calls:
            return CompletionResult(
                text=_gemini_text(content), total_tokens=total_tokens
            )

        body["contents"].append(content)
        results = await _run_calls(
            execute_tool, [(c.get("name", ""), c.get("args") or {}) for c in calls]
        )
        body["contents"].append(
            {
                "role": "user",
                "parts": [
                    _gemini_response(call, result)
                    for call, result in zip(calls, results, strict=True)
                ],
            }
        )
        if refresh is not None:
            update = refresh()
            prompted = _with_system(messages, update.system_prompt)
            _set(body, "systemInstruction", _gemini_system(_system_parts(prompted)))
            _set(body, "tools", _gemini_tools(update.tools))

    logger.warning(
        "chat_tool_rounds_exhausted", model=config.model, rounds=_MAX_TOOL_ROUNDS
    )
    body.pop("tools", None)
    return CompletionResult(
        text=_gemini_text(await _round()), total_tokens=total_tokens
    )


async def _run_calls(
    execute_tool: ToolExecutor,
    calls: list[tuple[str, dict[str, Any]]],
) -> list[str]:
    """Run one round's tool calls concurrently, results in request order.

    Models routinely ask for several at once. Awaiting them in turn makes the
    reply wait for the sum of their latencies instead of the slowest, which on
    SMS competes with the provider's delivery timeout.
    """
    if len(calls) == 1:
        return [await execute_tool(*calls[0])]
    return list(await asyncio.gather(*(execute_tool(n, a) for n, a in calls)))


def _decode_args(fn: dict[str, Any]) -> dict[str, Any]:
    """Tool arguments arrive as a JSON *string*, and a model can emit a broken
    one. An empty dict lets the tool fail on its own terms rather than taking
    the whole reply down."""
    raw = fn.get("arguments") or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(
            "chat_tool_bad_arguments", tool=fn.get("name"), raw=str(raw)[:200]
        )
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [{"type": "function", "function": t} for t in tools or []]


def _sampling(config: LLMConfig, *, tools: bool) -> dict[str, Any]:
    """Temperature, token limit and reasoning effort. On `openai`, what the
    model takes (services/openai_models.py); elsewhere as configured."""
    if config.provider == "deepgram":
        # `/v1/think` refuses a field it does not take, `max_tokens` among
        # them (it has no output limit). Reasoning effort only when set.
        body = {"temperature": config.temperature}
        if config.reasoning_effort:
            body["reasoning_effort"] = config.reasoning_effort
        return body
    if config.provider != "openai":
        body: dict[str, Any] = {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if config.reasoning_effort:
            # OpenAI-compatible reasoning models and Grok's (xai, which the
            # API refuses `minimal` for); ignored when unset.
            body["reasoning_effort"] = config.reasoning_effort
        return body
    from turncall.services.openai_models import chat_params

    params = chat_params(
        config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning_effort=config.reasoning_effort,
        tools=tools,
    )
    for dropped in params.dropped:
        logger.warning("openai_param_dropped: {dropped}", dropped=dropped)
    body = {"max_completion_tokens": params.max_completion_tokens}
    if params.temperature is not None:
        body["temperature"] = params.temperature
    if params.reasoning_effort:
        body["reasoning_effort"] = params.reasoning_effort
    return body


async def _complete_text_openai(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    api_key: str,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolExecutor | None = None,
    refresh: TurnRefresh | None = None,
) -> CompletionResult:
    """Chat-completions call, with an optional tool loop.

    Without tools this is the single POST it has always been. With them, each
    round runs whatever the model asked for and feeds the results back until
    it answers in words or hits the cap.
    """
    base_url = _resolve_base_url(config)
    deepgram = config.provider == "deepgram"
    # Deepgram serves the same body at `/think`, with its own auth scheme.
    url = f"{base_url}/think" if deepgram else f"{base_url}/chat/completions"

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"{'Token' if deepgram else 'Bearer'} {api_key}"

    body: dict[str, Any] = {
        "model": config.model,
        # Copied: the loop appends to this, and the caller's history is theirs.
        "messages": list(messages),
        **_sampling(config, tools=bool(tools)),
    }
    if deepgram and (opt_out := mip_opt_out(config.model)) is not None:
        body["mip_opt_out"] = opt_out
    if config.provider == "openrouter" and config.fallback_models:
        # OpenRouter's `models` array — tried in order, primary first.
        body["models"] = [config.model, *config.fallback_models]
    _set(body, "tools", _openai_tools(tools))

    client = get_http_client()
    total_tokens = 0

    async def _round() -> dict[str, Any]:
        nonlocal total_tokens
        response = await client.post(url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        data = response.json()
        total_tokens += data.get("usage", {}).get("total_tokens", 0)
        return data["choices"][0]["message"]

    for _ in range(_MAX_TOOL_ROUNDS):
        message = await _round()
        calls = message.get("tool_calls") if execute_tool else None
        if not calls:
            return CompletionResult(
                text=message.get("content") or "", total_tokens=total_tokens
            )

        body["messages"].append(message)
        results = await _run_calls(
            execute_tool,
            [
                (
                    c.get("function", {}).get("name", ""),
                    _decode_args(c.get("function", {})),
                )
                for c in calls
            ],
        )
        body["messages"].extend(
            {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": result,
            }
            for call, result in zip(calls, results, strict=True)
        )
        if refresh is not None:
            update = refresh()
            body["messages"] = _with_system(body["messages"], update.system_prompt)
            _set(body, "tools", _openai_tools(update.tools))

    # Cap reached. Withhold the tools so the model has to answer in words: an
    # SMS with a mediocre answer beats an SMS that never arrives.
    logger.warning(
        "chat_tool_rounds_exhausted", model=config.model, rounds=_MAX_TOOL_ROUNDS
    )
    body.pop("tools", None)
    message = await _round()
    return CompletionResult(
        text=message.get("content") or "", total_tokens=total_tokens
    )


async def complete_text(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    *,
    aws: AWSConfig | None = None,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolExecutor | None = None,
    credentials: Credentials | None = None,
    refresh: TurnRefresh | None = None,
) -> CompletionResult:
    """Generate a text completion using the agent's LLM config.

    `credentials` are the project's (services/credentials.for_project), so chat,
    SMS, post-call analysis and the transfer briefing run on the account a
    voice call on the same project would. Omitted = the platform's keys.

    Supports: openai, ollama, custom_openai (BYOM), anthropic (Claude),
    openrouter, bedrock, google (Gemini), xai (Grok), deepgram (`/v1/think`).

    `aws` carries the agent's credential block for the bedrock provider. Callers
    that hold an AgentConfig should pass it; omitting it falls back to the
    ambient boto3 chain, which is not the agent's configured principal.

    `tools` + `execute_tool` opt into function calling. Every provider here
    supports it, each in its own dialect. Omitting them sends exactly the
    request this function always sent — which callers like post-call analysis
    and the transfer briefing depend on, since a tool call there would be
    nonsense.

    `refresh` is asked after every round of tool calls for the system prompt
    and tools the next round runs on (#430): a skill loaded in one round is in
    the next. The first system message is the one it replaces.

    Note: openrouter is blocked for customer SMS/Chat conversations at the
    sms_chat boundary, but allowed here for internal callers like post-call
    analysis. See ADR-0003.
    """
    # `LLMConfig.model` used to default to OpenAI's model for every provider,
    # and `model_dump()` persisted that into existing agents — so resolve
    # before dispatching, and hand every branch the same value. See
    # services/llm_models.py.
    config = config.model_copy(
        update={
            "model": resolve_llm_model(
                config.provider, config.model, base_url=config.base_url
            )
        }
    )

    credentials = credentials or current()
    api_key = _resolve_api_key(config, credentials)

    logger.debug(
        "llm_text_request",
        provider=config.provider,
        model=config.model,
        message_count=len(messages),
    )

    if config.provider == "bedrock":
        result = await _complete_text_bedrock(
            config,
            credentials.aws(aws or AWSConfig()),
            messages,
            tools,
            execute_tool,
            refresh,
        )
    elif config.provider == "anthropic":
        result = await _complete_text_anthropic(
            config, messages, api_key, tools, execute_tool, refresh
        )
    elif config.provider == "google":
        result = await _complete_text_google(
            config, messages, api_key, tools, execute_tool, refresh
        )
    else:
        result = await _complete_text_openai(
            config, messages, api_key, tools, execute_tool, refresh
        )

    logger.debug(
        "llm_text_response",
        provider=config.provider,
        model=config.model,
        tokens=result.total_tokens,
        reply_length=len(result.text),
    )

    return result
