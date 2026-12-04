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
        ScenarioError: The block names an unknown provider or service, or
            both a provider and a service.
    """
    if "provider" not in block:
        if problem := _unknown_service(block):
            raise ScenarioError(problem)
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


def _block(definition: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The definition's `judge` and its `transcription` block, each {} if absent."""
    judge = definition.get("judge")
    judge = judge if isinstance(judge, dict) else {}
    block = judge.get("transcription")
    return judge, block if isinstance(block, dict) else {}


def _unknown_service(block: dict[str, Any]) -> str | None:
    """Why a block of pipecat's own (`service:`) cannot be built, or None."""
    service = block.get("service")
    if "provider" in block or service is None:
        return None
    if str(service).lower() in _PIPECAT_SERVICES:
        return None
    return (
        f"judge.transcription.service {service!r} is not one pipecat builds "
        "(moonshine, whisper); a hosted transcriber is a provider: one of "
        f"{', '.join(sorted(PROVIDERS))}"
    )


def check(definition: dict[str, Any]) -> None:
    """Refuse a `judge.transcription` block no run could build, at the API.

    Pipecat's parser only checks that the block is a mapping, so without this
    an unknown provider would be stored and error every audio run. A typed
    `provider:` block is #502's, so no definition before it carried one. A
    `service:` pipecat cannot build is refused only when the definition's
    judge is audio: a text run never reads the block, so one stored before
    #502 may have run, and it is warned about instead (`warnings`).

    Raises:
        ScenarioError: What is wrong with the block.
    """
    judge, block = _block(definition)
    if "provider" not in block:
        problem = _unknown_service(block)
        if problem and judge.get("modality") == "audio":
            raise ScenarioError(problem)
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


def warnings(definition: dict[str, Any]) -> list[dict[str, Any]]:
    """`transcription_unbuildable` for a `service:` no audio run can build,
    which `check` lets through on a judge that is not audio."""
    problem = _unknown_service(_block(definition)[1])
    if problem is None:
        return []
    return [
        {
            "code": "transcription_unbuildable",
            "message": f"an audio run of this scenario errors: {problem}",
        }
    ]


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
    from turncall.orchestrator.eval_services import language_code

    try:
        return language_code(value)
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
    from turncall.adapters.aiohttp_client import get_aiohttp_session
    from turncall.evals.judges import JudgeUnavailable
    from turncall.orchestrator.eval_services import deepgram_segmented_stt
    from turncall.services.credentials import current

    api_key = current().api_key("deepgram")
    if not api_key:
        raise JudgeUnavailable(
            "the deepgram judge transcription needs a Deepgram key: connect one "
            "for this project (a deepgram project credential) or set "
            "DEEPGRAM_API_KEY"
        )
    language = config.get("language")
    return deepgram_segmented_stt(
        api_key=api_key,
        # Borrowed, never closed here: the process's shared session.
        aiohttp_session=get_aiohttp_session(),
        base_url=DEEPGRAM_BASE_URL,
        model=config.get("model") or None,
        language=_language(language) if language else None,
    )
