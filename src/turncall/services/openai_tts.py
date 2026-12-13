"""What OpenAI's Realtime TTS accepts of an agent's `tts` block (#555).

`tts.provider: "openai"` is built on pipecat's `OpenAIRealtimeTTSService`, since
OpenAI shuts the Speech API (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`) down on
2027-01-06. Stored agents name Speech API models and voices the Realtime API
does not have, and pipecat validates neither, so TurnCall reads them as unset
here: the build and the agent read ask the same functions, and cannot disagree.

Pure: no pipecat import. The one list of voices is `SUPPORTED_VOICES`.
"""

from __future__ import annotations

from typing import Any

from turncall.services.llm_models import tts_retirement

# The Realtime API's voices (OpenAI's Realtime guide). The Speech API also had
# `fable`, `nova` and `onyx`, which pipecat's own `VALID_VOICES` still lists.
SUPPORTED_VOICES = frozenset(
    {
        "alloy",
        "ash",
        "ballad",
        "coral",
        "echo",
        "sage",
        "shimmer",
        "verse",
        "marin",
        "cedar",
    }
)

# Sent when no voice is set, and in place of an unsupported one. pipecat's own
# default is `marin`, which an agent that never chose it must not get.
FALLBACK_VOICE = "alloy"

# How long a reply's audio may go quiet before the reply is written off, as the
# Speech API client's 10 s read timeout was (`stop_frame_timeout_s`).
BETWEEN_CHUNKS_SECONDS = 10.0

# `tts.extra` keys copied onto pipecat's settings by name.
EXTRA_SETTINGS = ("instructions", "speed", "reasoning_effort")


def resolve_model(model: str | None) -> str | None:
    """The model to send, or None to leave pipecat's Realtime default.

    A Speech API model (retired 2027-01-06, read from the retirement table) is
    unset; anything else the author chose is passed through untouched.
    """
    if not model or tts_retirement("openai", model) is not None:
        return None
    return model


def resolve_voice(voice: str | None) -> str:
    """A voice the Realtime API has: the author's, else `FALLBACK_VOICE`."""
    return voice if voice in SUPPORTED_VOICES else FALLBACK_VOICE


def unsupported_voice_message(field: str, voice: str | None) -> str | None:
    """Why this voice is not what runs, or None when it is (or none is set).

    One sentence for the agent read and the build's log.
    """
    if not voice or voice in SUPPORTED_VOICES:
        return None
    return (
        f"{field}: OpenAI's Realtime voices have no '{voice}', so "
        f"'{FALLBACK_VOICE}' runs instead. Choose one of "
        f"{', '.join(sorted(SUPPORTED_VOICES))}."
    )


def voice_warning(field: str, voice: str | None) -> dict[str, Any] | None:
    """The agent read's `tts_voice_unsupported` warning for `field`."""
    message = unsupported_voice_message(field, voice)
    if message is None:
        return None
    return {
        "code": "tts_voice_unsupported",
        "message": message,
        "voice": voice,
        "replacement": FALLBACK_VOICE,
        "field": field,
    }
