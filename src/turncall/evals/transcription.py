"""Who transcribes the agent's audio for the judge in an audio eval (#502).

Pipecat builds two transcribers itself, both local models (`service: moonshine`
or `whisper`), and reaches any other through `factory` — a dotted path it
imports, which `scenario.reject_factories` refuses from a request body. So a
hosted one is a typed **provider** naming a factory TurnCall ships, the shape
the judge already has (`evals.judges`): `judge.transcription: {provider:
deepgram}` in a definition, or `EVAL_BOT_TRANSCRIPTION_PROVIDER` for the
platform.

Precedence is the #119 rule: the scenario's block, then the platform's, then
Moonshine, a block taken whole. Moonshine stays the default so that no verdict
changes because a Deepgram key happens to exist.
"""

from __future__ import annotations

from typing import Any

from turncall.evals.scenario import ScenarioError

# provider -> the block pipecat reads. Moonshine is pipecat's own service, so it
# compiles to `service:`; Deepgram to a factory in this module. The mapping is
# the allowlist.
PROVIDERS: dict[str, dict[str, str]] = {
    "moonshine": {"service": "moonshine"},
    "deepgram": {"factory": "turncall.evals.transcription.deepgram"},
}

# The keys a typed block may carry beside `provider`. Both are read by every
# provider here; anything else would be dropped without a word.
_TYPED_KEYS = frozenset({"provider", "model", "language"})

# What pipecat builds from `service:` itself (`stt_service_from_config`).
_PIPECAT_SERVICES = frozenset({"moonshine", "whisper"})

# Module-level so a test can point the request at a local server; a scenario
# cannot set it, since the request carries the project's Deepgram key.
DEEPGRAM_BASE_URL = "https://api.deepgram.com"

_PROVIDER_BY_FACTORY = {
    block["factory"]: name for name, block in PROVIDERS.items() if "factory" in block
}


def default_block(provider: Any = None) -> dict[str, Any] | None:
    """The platform's transcription block, or None when none is configured."""
    return {"provider": str(provider)} if provider is not None else None


def compile_block(block: dict[str, Any]) -> dict[str, Any]:
    """A `judge.transcription` block as pipecat reads it.

    A typed block (`provider:`) becomes its service or factory, keeping its
    `model` and `language`; a block of pipecat's own (`service:`) is left as
    written.

    Raises:
        ScenarioError: The block names an unknown provider, or both a
            provider and a service.
    """
    if "provider" not in block:
        return dict(block)
    if "service" in block:
        raise ScenarioError(
            "judge.transcription names both a provider and a service: name one of them"
        )
    provider = str(block["provider"])
    if provider not in PROVIDERS:
        raise ScenarioError(
            f"unknown judge.transcription provider {provider!r} "
            f"(one of: {', '.join(sorted(PROVIDERS))})"
        )
    compiled: dict[str, Any] = dict(PROVIDERS[provider])
    for key in ("model", "language"):
        if block.get(key):
            compiled[key] = block[key]
    return compiled


def check(definition: dict[str, Any]) -> None:
    """Refuse a `judge.transcription` block no run could build, at the API.

    Pipecat's parser only checks that the block is a mapping, so without this
    an unknown provider or a `service: deepgram` would be stored and error
    every audio run.

    Raises:
        ScenarioError: What is wrong with the block.
    """
    judge = definition.get("judge")
    block = judge.get("transcription") if isinstance(judge, dict) else None
    if not isinstance(block, dict):
        return
    if "provider" not in block:
        service = block.get("service")
        if service is not None and str(service).lower() not in _PIPECAT_SERVICES:
            raise ScenarioError(
                f"judge.transcription.service {service!r} is not one pipecat "
                "builds (moonshine, whisper); a hosted transcriber is a "
                f"provider: one of {', '.join(sorted(PROVIDERS))}"
            )
        return
    compile_block(block)
    unknown = sorted(set(block) - _TYPED_KEYS)
    if unknown:
        raise ScenarioError(
            f"judge.transcription takes provider, model and language; "
            f"not {', '.join(unknown)}"
        )
    if block.get("language") is not None:
        _language(block["language"])


def provider_of(transcriber: dict[str, Any] | None) -> str | None:
    """Which provider a compiled block is, for `harness_config`; None for a
    text run, which transcribes nothing."""
    if transcriber is None:
        return None
    factory = transcriber.get("factory")
    if factory:
        return _PROVIDER_BY_FACTORY.get(factory)
    # Pipecat's own default when a block names no service.
    return str(transcriber.get("service") or "moonshine").lower()


def _language(value: Any) -> Any:
    """A language code as pipecat's `Language`."""
    from pipecat.transcriptions.language import Language

    try:
        return Language(str(value).strip())
    except ValueError as exc:
        raise ScenarioError(
            f"judge.transcription.language {value!r} is not a language code "
            "like 'en' or 'es'"
        ) from exc


def deepgram(config: dict[str, Any]) -> Any:
    """Deepgram's pre-recorded API as the judge's transcriber.

    Pipecat's segmented service — one request per bot reply, which is what the
    harness needs to time a transcript to the audio it came from. The key
    resolves as the judge's does (project credential, then `DEEPGRAM_API_KEY`),
    and never from the scenario.
    """
    from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService

    from turncall.adapters.aiohttp_client import get_aiohttp_session
    from turncall.evals.judges import JudgeUnavailable
    from turncall.services.credentials import current

    api_key = current().api_key("deepgram")
    if not api_key:
        raise JudgeUnavailable(
            "the deepgram judge transcription needs a Deepgram key: connect one "
            "for this project (a deepgram project credential) or set "
            "DEEPGRAM_API_KEY"
        )
    settings: dict[str, Any] = {}
    if config.get("model"):
        settings["model"] = config["model"]
    if config.get("language"):
        settings["language"] = _language(config["language"])
    return DeepgramSegmentedSTTService(
        api_key=api_key,
        # Borrowed, never closed here: the process's shared session.
        aiohttp_session=get_aiohttp_session(),
        base_url=DEEPGRAM_BASE_URL,
        settings=DeepgramSegmentedSTTService.Settings(**settings),
    )
