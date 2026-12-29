"""Advisory warnings derivable from an agent config alone (#148).

Two things an author needs told and neither of which may be a refusal.

A **respelling** that happens to look like IPA — `{"Metformin": "metformin"}` —
passes #140's notation validator, because every character in it is a legal IPA
symbol. It then reaches the provider as real markup: measured on Deepgram,
`met for min` synthesizes 25% more audio than the unhinted sentence, so the
voice says something else and the author hears about it from a caller. The check
is a heuristic, so it warns; `{"papa": "papa"}` is a correct transcription and a
validator that refused it would break a working agent to prevent a
mispronunciation.

Whether the voice can **read** the markup was already known at pipeline build
(#147) and said in a log line there — mid-call, to whoever reads server logs,
about a config written days earlier. It follows from `provider` + the resolved
`model` + `pronunciations`, so it belongs where the config is written.

Lives in `orchestrator/` because answering the second question means asking
pipecat — `format_pronunciation` and `ELEVENLABS_PHONEME_MODELS` — and this
package is where pipecat imports stay (CLAUDE.md). The API layer calls it from a
response validator the way `EvalScenarioResponse` calls `assertion_warnings`
(#95).
"""

import re
from collections.abc import Collection
from datetime import date
from typing import Any, cast
from urllib.parse import urlparse

from loguru import logger

from turncall.domain.models import AgentConfig
from turncall.orchestrator import deepgram_llm_config

# Any word/IPA pair is enough to ask a provider whether it has a dialect at all;
# the answer does not depend on the word. Both are real so a future provider
# that validates its input still answers the question asked.
_PROBE_WORD = "Metformin"
_PROBE_IPA = "mɛtˈfɔɹmɪn"


def config_warnings(
    config: AgentConfig, kb_modes: Collection[str] = (), *, today: date | None = None
) -> list[dict[str, Any]]:
    """Everything worth telling an author about this config, in `{code, message}`.

    `kb_modes` are the modes of the agent's linked knowledge bases, which live
    in their own table rather than the config. `today` is the clock the TTS
    retirement warnings read, for tests.

    Never raises: the caller is a read of an agent, and losing the row to a
    failed advisory check would be a far worse bug than the one being reported.
    """
    try:
        return [
            warning
            for warning in (
                _respelling_warning(config),
                _readability_warning(config),
                knowledge_mode_warning(config, kb_modes),
                skills_on_s2s_warning(config),
                expressive_on_s2s_warning(config),
                *voice_cannot_express_warnings(config),
                cartesia_not_english_warning(config),
                procedures_on_s2s_warning(config),
                keyterms_on_s2s_warning(config),
                flux_turns_on_s2s_warning(config),
                unsendable_keyterms_warning(config),
                *_retiring_model_warnings(config),
                *deepgram_llm_config.program_warnings(config.llm),
                *_tts_warnings(config, today=today),
            )
            if warning is not None
        ]
    except Exception as exc:  # pragma: no cover - defence, not a branch
        # Logged rather than swallowed (`coding-style.md`): silence here is how
        # a check that stopped running goes unnoticed for a release.
        logger.warning("agent_config_warnings_failed: {error}", error=str(exc))
        return []


def knowledge_mode_warning(
    config: AgentConfig, kb_modes: Collection[str]
) -> dict[str, Any] | None:
    """KB modes this agent's pipeline drops (#254), named with the provider.

    `auto` on any S2S agent: auto retrieval runs on each turn just before the
    LLM, and a speech-to-speech model has no such point. `prompt` and `tool`
    run everywhere. pipeline_builder drops what this names, so the build and
    the agent read cannot disagree.
    """
    if config.pipeline_mode != "s2s" or "auto" not in kb_modes:
        return None
    provider = config.s2s.provider
    return {
        "code": "knowledge_mode_unsupported",
        "message": (
            "A knowledge base linked in 'auto' mode is ignored on this S2S agent "
            f"({provider}): auto retrieval runs before each LLM turn, and a "
            "speech-to-speech model has no such point. Link it in 'tool' or "
            "'prompt' mode, or use pipeline_mode='cascade'."
        ),
        "modes": ["auto"],
        "provider": provider,
    }


def skills_on_s2s_warning(config: AgentConfig) -> dict[str, Any] | None:
    """Skills listed on an S2S agent (#428), which loads none.

    A load changes the prompt and tools mid-call, and a realtime session reads
    no such change after it starts on most providers. `skill_loader` skips the
    skills on exactly this rule and logs this message, so the build and the
    agent read cannot disagree.
    """
    if config.pipeline_mode != "s2s" or not config.skills:
        return None
    names = [ref.skill for ref in config.skills]
    return {
        "code": "skills_ignored_on_s2s",
        "message": (
            f"skills ({', '.join(names)}) are ignored on this S2S agent "
            f"({config.s2s.provider}): a realtime session takes no prompt or "
            "tool change mid-call, so calls run without them. Use "
            "pipeline_mode='cascade' to load skills."
        ),
        "skills": names,
        "provider": config.s2s.provider,
    }


def expressive_on_s2s_warning(config: AgentConfig) -> dict[str, Any] | None:
    """`expressive_conversation` on an S2S agent (#582), whose call never
    turns it on: a realtime model speaks for itself, with no TTS stage to
    perform the tags. `call_session.pipeline_params` goes by exactly this rule.
    """
    if config.pipeline_mode != "s2s" or not config.expressive_conversation:
        return None
    return {
        "code": "expressive_ignored_on_s2s",
        "message": (
            "expressive_conversation is ignored on this S2S agent "
            f"({config.s2s.provider}): a realtime model speaks for itself, with "
            "no TTS stage to perform expression tags. Use "
            "pipeline_mode='cascade' for an expressive conversation."
        ),
        "provider": config.s2s.provider,
    }


def voice_cannot_express_warnings(config: AgentConfig) -> list[dict[str, Any]]:
    """Each cascade voice that cannot perform expression tags (#582), with
    `expressive_conversation` on: that voice speaks only the words.

    Asked of pipecat's own expression adapter for the entry's provider and the
    model it runs, never a TurnCall list, so a voice pipecat learns to express
    is recognised with no change here. A provider this does not know is quiet:
    `TTSConfigSchema` is what refuses one.
    """
    if config.pipeline_mode != "cascade" or not config.expressive_conversation:
        return []
    warnings = []
    for field, entry in _tts_entries(config):
        model = _tts_that_runs(config.model_copy(update={"tts": entry}))
        if _can_express(entry.provider, model) is not False:
            continue
        hint = (
            " Only eleven_v3 and eleven_v4 can perform them."
            if entry.provider == "elevenlabs"
            else ""
        )
        warnings.append(
            {
                "code": "voice_cannot_express",
                "message": (
                    f"{field} ({entry.provider}, {model}) cannot perform "
                    "expression tags, so with expressive_conversation on it "
                    f"speaks only the words.{hint}"
                ),
                "field": field,
                "provider": entry.provider,
                "model": model,
            }
        )
    return warnings


def cartesia_not_english_warning(config: AgentConfig) -> dict[str, Any] | None:
    """A Cartesia voice on a non-English agent with `expressive_conversation`
    on (#582): Cartesia performs its emotions in English only, as pipecat's
    `CartesiaExpressionAdapter` says."""
    if config.pipeline_mode != "cascade" or not config.expressive_conversation:
        return None
    language = config.language
    if language.lower().split("-")[0] == "en":
        return None
    fields = [f for f, entry in _tts_entries(config) if entry.provider == "cartesia"]
    if not fields:
        return None
    return {
        "code": "cartesia_emotions_english_only",
        "message": (
            f"{', '.join(fields)} (cartesia): Cartesia's emotions work in "
            f"English only, so on this agent's language ({language}) its "
            "voice keeps a neutral delivery."
        ),
        "fields": fields,
        "language": language,
    }


def _tts_entries(config: AgentConfig) -> list[tuple[str, Any]]:
    return [
        ("tts", config.tts),
        *((f"tts.failover[{i}]", entry) for i, entry in enumerate(config.tts.failover)),
    ]


def voice_can_express(config: AgentConfig) -> bool:
    """Whether `config.tts`'s voice performs expression tags. A provider this
    does not know is taken as one that cannot: its voice hears only words."""
    return _can_express(config.tts.provider, _tts_that_runs(config)) is True


def _can_express(provider: str, model: str | None) -> bool | None:
    """Whether pipecat's expression adapter for this voice performs anything.

    ElevenLabs decides by model, on the service instance: pipecat's HTTP
    service carries that rule (audio tags on `eleven_v3`/`eleven_v4`), so it
    is the one asked. Building it opens no connection. None for a provider
    this does not know.
    """
    if provider == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService

        service = ElevenLabsHttpTTSService(
            api_key="unused",
            # Read only by a synthesis request, which this never makes.
            aiohttp_session=cast(Any, None),
            settings=ElevenLabsHttpTTSService.Settings(model=model),
        )
        return service.get_expression_adapter().capabilities() is not None
    service_cls = _tts_service_class(provider)
    if service_cls is None:
        return None
    return service_cls.expression_adapter_class().capabilities() is not None


def procedures_on_s2s_warning(config: AgentConfig) -> dict[str, Any] | None:
    """Procedures on an S2S agent (#444), which follows none.

    The window is a context message put before each caller turn, and a
    realtime model has no such point. `pipeline_builder` skips them on
    exactly this rule and logs this message, so the build and the agent read
    cannot disagree.
    """
    if config.pipeline_mode != "s2s" or not config.procedures:
        return None
    names = [procedure.name for procedure in config.procedures]
    return {
        "code": "procedures_ignored_on_s2s",
        "message": (
            f"procedures ({', '.join(names)}) are ignored on this S2S agent "
            f"({config.s2s.provider}): the window of the current step is put "
            "before each turn, and a realtime model has no such point, so "
            "calls run without them. Use pipeline_mode='cascade' to follow "
            "procedures."
        ),
        "procedures": names,
        "provider": config.s2s.provider,
    }


# The S2S providers whose session takes `stt.keyterms` (#455): OpenAI
# Realtime, as transcription keywords. The build (`s2s_config`) and the agent
# read both go by it.
S2S_KEYTERM_PROVIDERS = frozenset({"openai"})
# OpenAI refuses the whole session update over a keyword holding one of these.
_UNSENDABLE_KEYWORD = re.compile(r"[<>\r\n]")


def realtime_keywords(config: AgentConfig) -> tuple[list[str], list[str]]:
    """The keyterms an S2S session sends as transcription keywords, and those
    dropped for a character OpenAI refuses.

    Deduplicated keeping the first, blanks dropped: the API does both, a
    call-init inline agent skips it. None on a provider outside
    `S2S_KEYTERM_PROVIDERS` or through a gateway (`s2s.base_url`), which may
    not serve the model that takes them. OpenAI documents no limit on how
    many keywords a session takes, so none is cut.
    """
    if config.s2s.provider not in S2S_KEYTERM_PROVIDERS or config.s2s.base_url:
        return [], []
    terms = list(dict.fromkeys(t for t in config.stt.keyterms if t.strip()))
    dropped = [t for t in terms if _UNSENDABLE_KEYWORD.search(t)]
    return [t for t in terms if t not in dropped], dropped


def keyterms_on_s2s_warning(config: AgentConfig) -> dict[str, Any] | None:
    """`stt.keyterms` on an S2S agent that sends none of them (#455): a
    provider outside `S2S_KEYTERM_PROVIDERS`, whose realtime service
    transcribes on its own, or OpenAI Realtime through a gateway. The build
    skips them on exactly this rule and logs this message (`keyterms_skipped`).
    """
    if config.pipeline_mode != "s2s" or not config.stt.keyterms:
        return None
    provider = config.s2s.provider
    if provider not in S2S_KEYTERM_PROVIDERS:
        why = "its realtime service takes no transcription hints"
    elif config.s2s.base_url:
        gateway = urlparse(config.s2s.base_url).hostname or config.s2s.base_url
        why = (
            f"it runs through a gateway ({gateway}), which may not serve "
            "gpt-transcribe, the transcription model that takes keywords, so "
            "the session keeps its default transcription"
        )
    else:
        return None
    keyterms = list(config.stt.keyterms)
    return {
        "code": "keyterms_ignored_on_s2s",
        "message": (
            f"stt.keyterms ({', '.join(keyterms)}) are ignored on this S2S "
            f"agent ({provider}): {why}. OpenAI Realtime "
            "(s2s.provider='openai', no s2s.base_url) and "
            "pipeline_mode='cascade' use them."
        ),
        "keyterms": keyterms,
        "provider": provider,
    }


def flux_turns_on_s2s_warning(config: AgentConfig) -> dict[str, Any] | None:
    """`flux_turns` set on an S2S agent (#503), which builds no STT: neither
    the API nor acceptance checks it there. The build logs this message
    (`flux_turns_skipped`), on exactly this rule."""
    if config.pipeline_mode != "s2s":
        return None
    entries = [("stt", config.stt)] + [
        (f"stt.failover[{i}]", e) for i, e in enumerate(config.stt.failover)
    ]
    fields = [f"{name}.flux_turns" for name, e in entries if e.flux_turns != "flux"]
    if not fields:
        return None
    return {
        "code": "flux_turns_ignored_on_s2s",
        "message": (
            f"{', '.join(fields)} is ignored on this S2S agent "
            f"({config.s2s.provider}): its realtime service decides the "
            "caller's turn, with no STT stage. Use pipeline_mode='cascade' "
            "for Flux with Smart Turn."
        ),
        "fields": fields,
        "provider": config.s2s.provider,
    }


def unsendable_keyterms_warning(config: AgentConfig) -> dict[str, Any] | None:
    """Keyterms an OpenAI Realtime session drops (#455): one holding `<`, `>`
    or a line break, over which OpenAI refuses the whole session update."""
    if config.pipeline_mode != "s2s":
        return None
    _, dropped = realtime_keywords(config)
    if not dropped:
        return None
    return {
        "code": "keyterms_unsendable_on_s2s",
        "message": (
            f"stt.keyterms {dropped!r} are not sent on this S2S agent "
            f"({config.s2s.provider}): OpenAI Realtime refuses a transcription "
            "keyword holding '<', '>' or a line break. Remove or reword them."
        ),
        "keyterms": dropped,
        "provider": config.s2s.provider,
    }


def _retiring_model_warnings(config: AgentConfig) -> list[dict[str, Any]]:
    """Every LLM model this agent names that its vendor retires (#458).

    `analysis.model` runs on the agent's own provider. Warned whatever the
    pipeline mode: chat, SMS and post-call analysis run the agent's `llm` on
    an S2S agent too.
    """
    from turncall.services.llm_models import retiring_warnings

    llm = config.llm
    return retiring_warnings(
        ("llm.model", llm.provider, llm.model),
        *(
            (f"llm.failover[{i}].model", entry.provider, entry.model)
            for i, entry in enumerate(llm.failover)
        ),
        ("analysis.model", llm.provider, config.analysis.model),
    )


def _tts_warnings(config: AgentConfig, *, today: date | None) -> list[dict[str, Any]]:
    """The TTS entries' retiring models and unsupported voices (#555), for the
    primary voice and each `tts.failover` member.

    A voice or model only means something for an entry that runs on OpenAI's
    Realtime API, and the cross-provider Aura default is "never set" there
    (`_tts_model_voice`'s own rule). Warned whatever the pipeline mode, as the
    LLM's are: the read of the config is the same.
    """
    from turncall.orchestrator.pipeline_factory import _AURA_DEFAULT
    from turncall.services.llm_models import tts_retiring_warnings
    from turncall.services.openai_tts import voice_warning

    entries = [
        ("tts", config.tts),
        *((f"tts.failover[{i}]", entry) for i, entry in enumerate(config.tts.failover)),
    ]
    named = [
        (f"{field}.model", entry.provider, entry.model) for field, entry in entries
    ]
    voices = [
        voice_warning(f"{field}.voice", entry.voice)
        for field, entry in entries
        if entry.provider == "openai" and entry.voice != _AURA_DEFAULT
    ]
    return [*tts_retiring_warnings(*named, today=today), *(v for v in voices if v)]


def _respelling_warning(config: AgentConfig) -> dict[str, Any] | None:
    """Words whose "IPA" is the spelling typed back at us.

    Sharper than "contains no symbol outside ASCII lowercase", which fires on
    `si` (see) and `mi` (me) — real transcriptions of short English words.
    """
    suspicious = [
        word
        for word, ipa in config.tts.pronunciations.items()
        if _normalized(ipa) == _normalized(word)
    ]
    if not suspicious:
        return None
    return {
        "code": "pronunciation_looks_like_spelling",
        "message": (
            "tts.pronunciations: the pronunciation given for "
            f"{', '.join(suspicious)} is the spelling again, not IPA. It is "
            "accepted and sent to the voice as real markup, so the word is "
            "pronounced from those letters rather than mispronounced as before "
            "(e.g. 'met for min' for 'Metformin'). If it is genuinely the "
            "transcription, ignore this."
        ),
        "words": suspicious,
    }


def _normalized(value: str) -> str:
    return value.replace(" ", "").strip().lower()


def _readability_warning(config: AgentConfig) -> dict[str, Any] | None:
    """Say at create what #147 says at build: this voice will not read these."""
    if not config.tts.pronunciations:
        return None

    if config.pipeline_mode == "s2s":
        return {
            "code": "pronunciations_ignored_on_s2s",
            "message": (
                "tts.pronunciations is ignored on an S2S agent "
                "(pipeline_mode='s2s'): the model speaks directly and there is "
                "no TTS stage to apply the markup to."
            ),
            "words": sorted(config.tts.pronunciations),
        }

    provider = config.tts.provider
    service_cls = _tts_service_class(provider)
    if service_cls is None:
        return None

    model = _tts_that_runs(config)
    if service_cls.format_pronunciation(_PROBE_WORD, _PROBE_IPA) is None:
        reason = "has no pronunciation markup at all"
    elif not _model_reads_markup(provider, model, service_cls):
        reason = f"does not read pronunciation markup on model '{model}'"
    else:
        return None

    return {
        "code": "pronunciations_unreadable",
        "message": (
            f"tts.pronunciations: {provider} ({model}) {reason}, so these words "
            "are spoken as written: " + ", ".join(sorted(config.tts.pronunciations))
        ),
        "words": sorted(config.tts.pronunciations),
    }


def _model_reads_markup(provider: str, model: str | None, service_cls: Any) -> bool:
    """Whether this provider's *model* reads the dialect it has.

    Only ElevenLabs gates on the model: it reads SSML `<phoneme>` tags on the
    models in pipecat's `ELEVENLABS_PHONEME_MODELS` and nowhere else (#151
    measured that set and found it accurate — on `eleven_flash_v2_5` the tagged
    word is dropped). The set is pipecat's, never copied.
    """
    if provider != "elevenlabs":
        return True
    from pipecat.services.elevenlabs.tts import ELEVENLABS_PHONEME_MODELS

    return model in ELEVENLABS_PHONEME_MODELS


def _tts_service_class(provider: str) -> Any | None:
    """The pipecat class for a provider, imported only when it is the one used.

    None for a provider this does not know, which is a warning's business to
    stay quiet about — `TTSConfigSchema` is what refuses an unsupported one.
    """
    if provider == "deepgram":
        from pipecat.services.deepgram.tts import DeepgramTTSService

        return DeepgramTTSService
    if provider == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

        return ElevenLabsTTSService
    if provider == "openai":
        from pipecat.services.openai.tts import OpenAIRealtimeTTSService

        return OpenAIRealtimeTTSService
    if provider == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService

        return CartesiaTTSService
    if provider == "xai":
        from pipecat.services.xai.tts import XAIHttpTTSService

        return XAIHttpTTSService
    return None


def _tts_that_runs(config: AgentConfig) -> str | None:
    """What the pipeline would actually run, not `config.tts.model`: the
    model, or the voice where that is what runs (Deepgram's voice is its
    model; xAI TTS has no model).

    That field's default is Deepgram's, so an ElevenLabs agent that named no
    model would otherwise be told its voice is `aura-2-helena-en` — a diagnostic
    pointing at a model nothing is running.
    """
    from turncall.orchestrator.pipeline_factory import _tts_runs

    return _tts_runs(config)
