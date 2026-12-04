"""What `evals/` builds from pipecat outside its harness (#501, #502).

Pipecat is imported only under `orchestrator/` (CODING_STANDARDS.md), so the
eval modules ask here: masking a judge's error before it is stored, reading a
language code, and building the judge's Deepgram transcriber. Plain values in,
plain values (or a service the harness hands pipecat) out.
"""

from __future__ import annotations

from typing import Any


def mask_secrets(text: str) -> str:
    """`text` with any credential it quotes masked, by pipecat's own rule."""
    from pipecat.utils.security.redaction import redact_secrets

    return redact_secrets(text)


def language_code(value: Any) -> Any:
    """`value` as pipecat's `Language`.

    Raises:
        ValueError: Pipecat knows no such language.
    """
    from pipecat.transcriptions.language import Language

    return Language(str(value).strip())


def deepgram_segmented_stt(
    *,
    api_key: str,
    aiohttp_session: Any,
    base_url: str,
    model: str | None,
    language: Any,
) -> Any:
    """Pipecat's segmented Deepgram STT: one pre-recorded request per segment.

    `language` is a `Language` (`language_code`) or None; `model` None leaves
    pipecat's default.
    """
    from pipecat.services.deepgram.stt import DeepgramSegmentedSTTService

    settings: dict[str, Any] = {}
    if model:
        settings["model"] = model
    if language is not None:
        settings["language"] = language
    return DeepgramSegmentedSTTService(
        api_key=api_key,
        aiohttp_session=aiohttp_session,
        base_url=base_url,
        settings=DeepgramSegmentedSTTService.Settings(**settings),
    )
