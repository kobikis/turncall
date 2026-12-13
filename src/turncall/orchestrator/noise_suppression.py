"""Noise suppression: RNNoise on the caller's audio (#573).

The inbound mirror of ambience (ADR-0021): an agent that asks gets pipecat's
`RNNoiseFilter` on its transport's input, so STT, VAD and a realtime model hear
the caller with the background taken out. Every voice transport takes it from
`run_call`, cascade and S2S alike; an eval never does.

It is never a reason for a call to fail. A rate the filter does not run at is
skipped at build; an engine that cannot start, or a filter that raises, lets
the caller's audio through unfiltered. Each is recorded once as a stored-only
`noise_suppression.unavailable {reason}` call event (the shape of
`avatar.unavailable`), never dispatched, none without a database or in an eval.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter

from turncall.domain.enums import CallEventType, NoiseSuppressionUnavailableReason
from turncall.orchestrator.turn_metrics import store_call_event

if TYPE_CHECKING:
    from turncall.domain.models import AgentConfig
    from turncall.orchestrator.pipeline_factory import CallContext

# The rates the filter runs at: RNNoise works at 48 kHz and the filter resamples
# from these. Every voice transport's rate is among them.
FILTER_RATES = frozenset({8000, 16000, 24000, 32000, 44100, 48000})


class NoiseSuppressionUnavailability:
    """A call's `noise_suppression.unavailable` records: one per reason."""

    def __init__(self, call_context: CallContext) -> None:
        self._call_context = call_context
        self._recorded: set[NoiseSuppressionUnavailableReason] = set()

    async def record(self, reason: NoiseSuppressionUnavailableReason) -> None:
        if reason in self._recorded:
            return
        self._recorded.add(reason)
        logger.warning(
            "noise_suppression_unavailable",
            call_id=str(self._call_context.call_id),
            reason=str(reason),
        )
        if not self._call_context.records:
            return
        try:
            await store_call_event(
                self._call_context,
                CallEventType.NOISE_SUPPRESSION_UNAVAILABLE,
                {"reason": str(reason)},
            )
        except Exception:
            logger.exception("noise_suppression_record_error")


class ReportingRNNoiseFilter(RNNoiseFilter):
    """pipecat's RNNoise filter that says when it cannot filter, and then
    stands aside: audio passes through unfiltered, never an error."""

    def __init__(self, unavailable: NoiseSuppressionUnavailability) -> None:
        super().__init__()
        self._unavailable = unavailable
        self._failed = False

    async def start(self, sample_rate: int) -> None:
        # pipecat's start raises when the engine is missing or cannot start;
        # a call must never fail for that, so it is reported and swallowed.
        try:
            await super().start(sample_rate)
        except Exception:
            logger.exception("noise_suppression_start_error")
            self._rnnoise_ready = False
        if not self._rnnoise_ready:
            self._failed = True
            await self._unavailable.record(
                NoiseSuppressionUnavailableReason.ENGINE_UNAVAILABLE
            )

    async def filter(self, audio: bytes) -> bytes:
        if self._failed:
            return audio
        try:
            return await super().filter(audio)
        except Exception:
            logger.exception("noise_suppression_filter_error")
            self._failed = True
            await self._unavailable.record(
                NoiseSuppressionUnavailableReason.FILTER_FAILED
            )
            return audio


async def build_noise_filter(
    config: AgentConfig, call_context: CallContext, *, sample_rate: int
) -> ReportingRNNoiseFilter | None:
    """The call's input filter, or None for an agent that did not ask or a rate
    the filter cannot run at (the reason recorded)."""
    if not config.noise_suppression.enabled:
        return None
    unavailable = NoiseSuppressionUnavailability(call_context)
    if sample_rate not in FILTER_RATES:
        await unavailable.record(NoiseSuppressionUnavailableReason.UNSUPPORTED_RATE)
        return None
    return ReportingRNNoiseFilter(unavailable)
