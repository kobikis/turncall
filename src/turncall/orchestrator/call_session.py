"""Per-call session managing the Pipecat pipeline lifecycle."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import (
    PipelineParams,
    PipelineWorker,
    ProcessorUnusablePolicy,
)
from pipecat.utils.errors import ErrorCategory
from pipecat.workers.runner import WorkerRunner

from turncall.config import get_settings
from turncall.domain.enums import CallEventType, CallStatus
from turncall.orchestrator.live_control import (
    call_handlers,
    control_channel,
    stages_of,
)
from turncall.orchestrator.pipeline_factory import CallContext
from turncall.orchestrator.telemetry import (
    build_observers,
    build_span_attributes,
    is_tracing_active,
)
from turncall.services import telemetry_redaction
from turncall.services.credentials import MissingProviderKeyError
from turncall.services.live_call_channel import ControlRefused


def s2s_greeting_frame() -> LLMRunFrame:
    """The frame that opens an S2S session: a run of the pipeline's own context.

    The user aggregator answers an `LLMRunFrame` by pushing the context the
    pipeline was built with — tools included. A fresh `LLMContext` here used to
    start the session instead, and gpt-live-1 configures its session (its
    delegate's tools among it) from the first context it sees and never again,
    so an `openai_live` agent's delegate had no tools for the whole call (#243).
    """
    return LLMRunFrame()


async def run_until_pipeline_done(runner: WorkerRunner, worker: PipelineWorker) -> None:
    """Run `worker` under `runner` and return once its pipeline is done.

    A child worker does not end with its pipeline: an `openai_live` client
    delegate (#244) is one, and when the pipeline ends (the hangup gate's
    `EndWorkerFrame`) or is cancelled directly (a hangup, the duration or idle
    guard), pipecat 1.12's runner waited on it forever — the call was never
    finalized, `call.ended` never sent. Cancelling the runner once the
    pipeline is done ends the children too, and is a no-op otherwise.
    """
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    finished = asyncio.create_task(worker.wait())
    try:
        await asyncio.wait({run, finished}, return_when=asyncio.FIRST_COMPLETED)
        await runner.cancel(reason="pipeline finished")
        await run  # re-raises what the runner raised
    finally:
        for task in (run, finished):
            task.cancel()
        await asyncio.gather(run, finished, return_exceptions=True)


def pipeline_params(
    pipeline_mode: str, expressive_conversation: bool
) -> PipelineParams:
    """The pipeline params of a call. Metrics on so TTS/processing timing is
    visible: the event-loop stalls behind mid-word audio cut-outs show there,
    and the trace spans' TTFB/token attributes read them.

    Expressive conversation (#582) on a cascade call only: a realtime model
    speaks for itself, with no TTS stage to perform the tags, so on S2S the
    setting is the `expressive_ignored_on_s2s` warning and nothing else.
    """
    return PipelineParams(
        enable_metrics=True,
        enable_usage_metrics=True,
        enable_expressive_conversation=(
            expressive_conversation and pipeline_mode == "cascade"
        ),
    )


class CallSession:
    """Manages the lifecycle of a single voice call's Pipecat pipeline.

    Each active call has one CallSession. The session owns the transport,
    pipeline, and bridges pipeline events to the call state machine.
    """

    def __init__(
        self,
        call_context: CallContext,
        transport: object,
        pipeline: Pipeline,
        *,
        first_message: str | None = None,
        pipeline_mode: str = "cascade",
        s2s_provider: str | None = None,
        max_call_duration_seconds: int | None = None,
        idle_message: str = "",
        expressive_conversation: bool = False,
    ) -> None:
        self._call_context = call_context
        self._transport = transport
        self._pipeline = pipeline
        self._first_message = first_message
        self._pipeline_mode = pipeline_mode
        self._s2s_provider = s2s_provider
        self._max_call_duration_seconds = max_call_duration_seconds
        self._idle_message = idle_message
        self._expressive_conversation = expressive_conversation
        self._idle_strikes = 0
        self._task: PipelineWorker | None = None
        self._runner: WorkerRunner | None = None
        self._duration_guard: asyncio.Task | None = None
        self._greeting_task: asyncio.Task | None = None
        # Set once every processor is set up and has handled the StartFrame —
        # for a realtime service, once it has connected (#373).
        self._pipeline_started = asyncio.Event()
        self._running = False
        # An exception that escaped into start(), kept rather than only logged.
        # start() swallows it on purpose — a live call must still finalize —
        # but an eval has to tell a platform fault from an agent result, which
        # is the difference between `errored` and `failed`. Note this is NOT
        # how a refused provider shows up: pipecat ends that pipeline
        # gracefully, and an eval is supposed to score it `failed`.
        self._failure: BaseException | None = None
        # Why the call failed, when something did. A provider pipecat stops
        # using (bad key, unknown model) ends the pipeline gracefully, so
        # without this a 401 on the first turn read as the caller hanging up.
        self._error: str | None = None
        # Every error the pipeline reported, ending or not. A provider that
        # refuses a request without being marked unusable (Bedrock's model
        # access check, say) leaves the pipeline running and silent; an eval
        # then fails on "no response" with nothing saying why.
        self.pipeline_errors: list[str] = []
        # The caller hung up. What the pipeline reports after that, while it
        # winds down, is not why the call ended.
        self._caller_left = False

    @property
    def call_id(self) -> UUID:
        return self._call_context.call_id

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def failure(self) -> BaseException | None:
        """The exception that ended the pipeline, if one did."""
        return self._failure

    async def _build_telemetry(self) -> tuple[list, dict]:
        """Observers + span attributes for this call's pipeline task (ADR-0010).

        Loads the call row once (at start, not on the frame path) for
        direction/numbers; degrades to IDs-only if that read fails.
        """
        pipecat = get_settings().pipecat
        observers = build_observers(pipecat.enable_observers)
        ctx = self._call_context
        direction = transport = from_number = to_number = None
        try:
            call = None
            if ctx.records:
                async with ctx.session_factory() as session:
                    from turncall.storage.repositories import call_repo

                    call = await call_repo.get_call_by_id(session, ctx.call_id)
            if call:
                direction = call.direction
                transport = call.provider
                from_number = call.from_number
                to_number = call.to_number
        except Exception:
            logger.warning("telemetry_call_load_failed", call_id=str(ctx.call_id))
        attrs = build_span_attributes(
            project_id=ctx.project_id,
            agent_id=ctx.agent_id,
            call_sid=ctx.call_sid,
            direction=direction,
            transport=transport,
            from_number=from_number,
            to_number=to_number,
            # A redacting project's numbers stay off its spans, whatever
            # PIPECAT_TRACE_INCLUDE_PII says (#314).
            include_pii=pipecat.trace_include_pii
            and telemetry_redaction.current() is None,
        )
        return observers, attrs

    async def start(self) -> None:
        """Start the pipeline for this call."""
        if self._call_context.records:
            # Everything this call logs, and every span it starts, from here
            # on follows its project's redaction: the pipeline's tasks are
            # started from this one and inherit it (#314).
            await telemetry_redaction.for_project(
                self._call_context.project_id,
                sessions=self._call_context.session_factory,
            )
        logger.info(
            "call_session_starting",
            call_id=str(self.call_id),
            agent_id=str(self._call_context.agent_id),
        )

        self._runner = WorkerRunner()
        # Metrics on so TTS/processing timing is visible — needed to catch the
        # event-loop stalls behind transient mid-word audio cut-outs, and to feed
        # the trace spans' TTFB/token attributes.
        observers, span_attrs = await self._build_telemetry()
        # The other half of the eval RTVI bridge (ADR-0018). Appended
        # after the telemetry observers and outside PIPECAT_ENABLE_OBSERVERS:
        # this one is the protocol, not instrumentation, and the harness's
        # handshake configures it. Empty on every live call.
        from turncall.orchestrator.pipeline_factory import eval_rtvi_observers
        from turncall.orchestrator.turn_metrics import turn_metrics_observers

        # Turn metrics are product data (#176), not instrumentation, so they sit
        # outside PIPECAT_ENABLE_OBSERVERS like the RTVI bridge. None in an eval.
        observers = [
            *observers,
            *eval_rtvi_observers(self._pipeline),
            *turn_metrics_observers(self._call_context),
        ]
        self._task = PipelineWorker(
            self._pipeline,
            params=pipeline_params(self._pipeline_mode, self._expressive_conversation),
            observers=observers,
            # Pipecat 1.8 stops using an STT/TTS/LLM that can no longer work (bad
            # key, unknown model/voice, dead socket) instead of retrying per chunk.
            # The default CONTINUE would leave the caller on a silent line until
            # the 300s idle timeout; END drains and stops, so _finalize_call runs
            # promptly and the call is finalized instead of hanging.
            processor_unusable_policy=ProcessorUnusablePolicy.END,
            enable_tracing=is_tracing_active(),
            enable_turn_tracking=True,
            conversation_id=str(self.call_id),
            additional_span_attributes=span_attrs,
        )
        self._running = True
        self._watch_pipeline_start(self._task)

        # A hangup (Twilio 'stop' + WS close, or a WebRTC peer disconnect) closes
        # the transport but pushes NO EndFrame into the pipeline, so the runner
        # would hang forever and the finalize in this method's `finally` block would
        # never run — leaving the call stuck at in_progress. Cancelling the task on
        # disconnect makes run() return so the call is finalized. Works for every
        # transport (all emit on_client_disconnected); Pipecat appends handlers, so
        # this coexists with the recorder's flush handler.
        @self._transport.event_handler("on_client_disconnected")  # type: ignore[attr-defined]
        async def _end_pipeline_on_disconnect(*_args: object) -> None:
            logger.info("client_disconnected", call_id=str(self.call_id))
            self.caller_left()
            if self._task is not None:
                await self._task.cancel()

        greets_on_connect = _speaks_to_a_peer(self._transport)
        if greets_on_connect:
            # A WebRTC peer is not connected when the pipeline starts, and
            # pipecat drops audio written before it is: a first message
            # queued now played to nobody whenever the TTS beat ICE + DTLS (a
            # fast voice, a slow network, a TURN relay). Spoken on connect.
            greeted = False

            @self._transport.event_handler("on_client_connected")  # type: ignore[attr-defined]
            async def _greet_once_connected(*_args: object) -> None:
                nonlocal greeted
                if not greeted and self._task is not None:
                    greeted = True
                    await self._trigger_first_response(self._task)

        @self._task.event_handler("on_pipeline_error")
        async def _record_provider_error(_worker: object, frame: ErrorFrame) -> None:
            await self._on_pipeline_error(frame)

        self._duration_guard = self._start_duration_guard()
        self._arm_idle_guard()
        self._watch_failover()

        try:
            # Open before the call reads as live, closed when it stops running:
            # the API reaches the call through it (#215).
            async with control_channel(
                self._call_context,
                call_handlers(
                    self._queue_control_frame,
                    self._call_context,
                    lambda: stages_of(self._pipeline, self._task),
                    pipeline_mode=self._pipeline_mode,
                    s2s_provider=self._s2s_provider,
                ),
            ):
                await self._update_call_status(CallStatus.IN_PROGRESS)
                # Note: call.started event is fired by the inbound handler
                # (twilio_handlers / whatsapp_handlers) before the pipeline starts.

                if not greets_on_connect:
                    await self._trigger_first_response(self._task)
                await run_until_pipeline_done(self._runner, self._task)
        except asyncio.CancelledError:
            logger.info("call_session_cancelled", call_id=str(self.call_id))
        except Exception as exc:
            logger.exception("call_session_error", call_id=str(self.call_id))
            self._failure = exc
            await self._record_error("pipeline", exc)
        finally:
            self._running = False
            # A pipeline that never started leaves its greeting waiting.
            if self._greeting_task is not None:
                self._greeting_task.cancel()
            # Before finalizing: a call that ended on its own must not have the
            # guard fire minutes later against a worker that is already gone.
            if self._duration_guard is not None:
                self._duration_guard.cancel()
                self._duration_guard = None
            try:
                await self._finalize_call()
            except Exception:
                logger.exception("call_cleanup_error", call_id=str(self.call_id))
            # Kept a while for a warm transfer's briefing and post-call
            # analysis, which run after the pipeline (services/live_transcript).
            from turncall.services import live_transcript

            live_transcript.release(self.call_id)
            # Clean up MCP sessions
            if self._call_context.mcp_manager is not None:
                try:
                    await self._call_context.mcp_manager.close()
                except Exception:
                    logger.exception("mcp_cleanup_error", call_id=str(self.call_id))
            # Post-call analysis + call.ended are dispatched above on the
            # completing edge, also when the Twilio /status callback or the
            # end API ended the call first (#356). Cancelling the task on
            # on_client_disconnected guarantees we reach here promptly instead of
            # hanging in the runner.
            logger.info("call_session_ended", call_id=str(self.call_id))

    async def _queue_control_frame(self, frame: Frame) -> None:
        if self._task is None:
            raise ControlRefused("The call is not running")
        await self._task.queue_frame(frame)

    def _watch_pipeline_start(self, task: PipelineWorker) -> None:
        @task.event_handler("on_pipeline_started")
        async def _started(*_args: object) -> None:
            self._pipeline_started.set()

    async def _trigger_first_response(self, task: PipelineWorker) -> None:
        """Queue what makes the agent speak first."""
        if self._pipeline_mode == "s2s":
            if self._s2s_provider == "openai_live":
                # gpt-live-1 connects in setup(), before any frame is processed,
                # and drops the caller's audio until the session this frame
                # starts — so a wait here is the caller's first words lost (#256).
                await task.queue_frame(s2s_greeting_frame())
                return

            # Realtime, Gemini Live, Nova Sonic connect in setup(), and pipecat
            # 1.13 starts the pipeline once every processor is set up — so the
            # greeting goes then, not after a fixed wait (#373). A WebRTC call
            # also waits for its peer, which can connect before or after.
            async def _trigger_s2s_greeting() -> None:
                await self._pipeline_started.wait()
                logger.info("S2S: triggering initial greeting")
                await task.queue_frame(s2s_greeting_frame())

            self._greeting_task = asyncio.create_task(_trigger_s2s_greeting())
            return

        # Cascade: use TTSSpeakFrame for direct TTS playback
        from pipecat.frames.frames import LLMMessagesAppendFrame, TTSSpeakFrame

        if self._first_message:
            await task.queue_frame(
                TTSSpeakFrame(text=self._first_message, append_to_context=False)
            )
        else:
            await task.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Start the conversation."}],
                    run_llm=True,
                )
            )

    def caller_left(self) -> None:
        """The caller hung up: the call ends complete, whatever breaks next."""
        self._caller_left = True

    async def _on_pipeline_error(self, frame: ErrorFrame) -> None:
        """Record an error that ends the pipeline, so the call is finalized as
        failed with the reason on its event log (ADR-0008)."""
        processor = frame.processor
        noted = f"{processor}: {frame_error(frame)}"
        if (
            noted not in self.pipeline_errors
            and len(self.pipeline_errors) < _MAX_PIPELINE_ERRORS
        ):
            self.pipeline_errors.append(noted)
        if self._caller_left:
            # Audio still queued for a peer that is gone: pipecat 1.14's
            # output write times out and reports it as permanent.
            logger.info(
                "error_after_caller_left", call_id=str(self.call_id), error=noted
            )
            return
        if frame.category is ErrorCategory.CONTENT_FILTERED:
            # The provider refused this request's content (#456): not the
            # service's health, so the call goes on (and stays on this LLM),
            # but nothing answers the turn. Said, without failing the call.
            await self._log_error(
                str(processor),
                readable_error(frame.error),
                provider=provider_of(processor),
                content_filtered=True,
            )
            return
        if not (frame.fatal or (processor is not None and not processor.is_usable)):
            return
        provider = provider_of(processor)
        if provider and frame.category in _KEY_REFUSED:
            # A key that is there but wrong (a missing one never gets this far).
            error = (
                f"The {provider} API key was rejected: {readable_error(frame.error)}"
            )
            await self._record_error(
                str(processor), error, provider=provider, key_rejected=True
            )
            return
        # The vendor, whatever the stage is called (a TurnCall subclass's
        # name, `HandoffGeminiLive#0`), so a console can say whose it is (#520).
        named = {"provider": provider} if provider else {}
        await self._record_error(str(processor), frame_error(frame), **named)

    def _watch_failover(self) -> None:
        """Record each provider failover (#222, #223): a `provider.failover`
        event on a call, and among the iteration's agent errors on an eval,
        which has no event log. The switch absorbs the error, so nothing else
        would."""
        from turncall.orchestrator.failover import FailoverGroup

        processors = self._pipeline.processors
        # A client delegate's group (#246) sits outside the pipeline, behind
        # the live service.
        candidates = [
            *processors,
            *(getattr(p, "delegate_llm", None) for p in processors),
        ]
        for group in candidates:
            if isinstance(group, FailoverGroup):
                self._record_failovers(group)

    def _record_failovers(self, group: Any) -> None:
        role = group.role

        @group.event_handler("on_failover")  # type: ignore[untyped-decorator]
        async def _on_failover(
            _group: object, src: str, dst: str, frame: ErrorFrame
        ) -> None:
            error = readable_error(frame.error)
            logger.warning(
                "provider_failover",
                call_id=str(self.call_id),
                role=role,
                src=src,
                dst=dst,
                error=error,
            )
            if len(self.pipeline_errors) < _MAX_PIPELINE_ERRORS:
                self.pipeline_errors.append(
                    f"{role} failed over from {src} to {dst}: {error}"
                )
            if self._call_context.records:
                await self._log_event(
                    CallEventType.PROVIDER_FAILOVER,
                    {"role": role, "from": src, "to": dst, "error": error},
                )

    def _arm_idle_guard(self) -> None:
        """React when the caller goes quiet after the agent has spoken.

        The timer itself is Pipecat's: `LLMUserAggregatorParams.user_idle_timeout`
        (set in the pipeline factory from `user_idle_timeout_ms`) starts on
        BotStoppedSpeaking and cancels when anyone speaks. It only tells us the
        caller has gone quiet; what to do about it is ours.

        Two strikes. The first speaks `idle_message`, the second ends the call —
        what a phone system is expected to do, and the point of the feature: a
        silent line otherwise bills until `max_call_duration_seconds` or the
        carrier gives up.

        The aggregator is found by walking the pipeline. Use `processors`, not
        `processors_with_metrics()`: the latter keeps only processors where
        `can_generate_metrics()` is true, which an aggregator is not, so it
        never returned one and the guard silently disarmed itself on every
        call. `processors` is a property holding every child, so recurse for
        the nested-pipeline case that `processors_with_metrics` handled itself.
        """
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMUserAggregator,
        )

        def _walk(processor: object) -> Iterator[object]:
            for child in getattr(processor, "processors", []):
                yield child
                yield from _walk(child)

        aggregator = next(
            (p for p in _walk(self._pipeline) if isinstance(p, LLMUserAggregator)),
            None,
        )
        if aggregator is None:
            logger.warning("idle_guard_no_aggregator", call_id=str(self.call_id))
            return

        @aggregator.event_handler("on_user_turn_started")  # type: ignore[misc]
        async def _reset_strikes(*_args: object) -> None:
            # Without this a caller who pauses once, speaks, then pauses again
            # is hung up on the second pause — the strikes have to count
            # consecutive silences, not silences per call.
            self._idle_strikes = 0

        @aggregator.event_handler("on_user_waiting")  # type: ignore[misc]
        async def _on_waiting(*_args: object) -> None:
            # User waiting (#505): quiet while an async tool the caller waits
            # on runs, or a gpt-live-1 delegation (#506). pipecat times it on
            # its own timer, armed only with `wait_reassurance` on, whose LLM
            # extension answers it; it is never a strike, since
            # `on_user_turn_idle` does not fire then.
            logger.info("user_waiting", call_id=str(self.call_id))

        @aggregator.event_handler("on_user_turn_idle")  # type: ignore[misc]
        async def _on_idle(*_args: object) -> None:
            live = self._live_service()
            if live is not None and live.delegating:
                # gpt-live-1 went quiet to wait for its delegate, and the
                # caller with it; pipecat holds the timer for a function call
                # in this pipeline or background work it announces (1.17), and
                # a delegation announces none (test_delegation_idle_hold.py).
                # The relayed answer re-arms it (#257). Not reached with a
                # reassuring delegate: its delegations are announced, so the
                # silence is user waiting instead (#506).
                logger.info("user_idle_while_delegating", call_id=str(self.call_id))
                return
            self._idle_strikes += 1
            logger.info(
                "user_idle",
                call_id=str(self.call_id),
                strike=self._idle_strikes,
            )
            if self._idle_strikes == 1:
                await self._speak_idle_prompt()
                return
            await self._end_for_silence()

    def _live_service(self) -> Any:
        """gpt-live-1's service on an `openai_live` call, else None."""
        if self._pipeline_mode != "s2s" or self._s2s_provider != "openai_live":
            return None
        from turncall.orchestrator.delegation_events import (
            DelegationTrackingLiveService,
        )

        return next(
            (
                p
                for p in self._pipeline.processors
                if isinstance(p, DelegationTrackingLiveService)
            ),
            None,
        )

    async def _speak_idle_prompt(self) -> None:
        """Ask if the caller is still there.

        Cascade speaks the configured line through TTS. S2S has no TTS stage —
        none of the realtime services handle a TTSSpeakFrame — so the model is
        asked to check in and says it in its own words, the same split
        `start()` already makes for the first message — gpt-live-1 as spoken
        commentary, since it reads no context after its first (#257).
        """
        if self._task is None:
            return

        live = self._live_service()
        if live is not None:
            await live.say(_S2S_CHECK_IN)
            return

        if self._pipeline_mode == "s2s":
            from pipecat.frames.frames import LLMMessagesAppendFrame

            await self._task.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": _S2S_CHECK_IN}],
                    run_llm=True,
                )
            )
            return

        from pipecat.frames.frames import TTSSpeakFrame

        await self._task.queue_frame(
            TTSSpeakFrame(text=self._idle_message, append_to_context=False)
        )

    async def _end_for_silence(self) -> None:
        """Give up on a caller who never came back.

        Recorded before the hangup for the same reason as the duration cap:
        `_finalize_call` derives ended_reason from the event log, and without
        this event the call reads as `assistant_ended_call` — true of the
        mechanism, wrong about what happened. See ADR-0008.
        """
        logger.info("call_customer_silent", call_id=str(self.call_id))
        await self._log_event(
            CallEventType.CALL_CUSTOMER_SILENT,
            {"strikes": self._idle_strikes},
        )
        if self._task is not None:
            await self._task.cancel()

    def _start_duration_guard(self) -> asyncio.Task | None:
        """Hang up when the call outlives `max_call_duration_seconds`.

        The field was accepted and validated 60-14400 and read by nothing, so
        nothing ever ended a call at the configured duration: a stuck one ran
        until the carrier or an idle timeout stopped it, billed the whole way.

        Cancelling the worker is how a hangup already ends a call here — see
        the disconnect handler above — so run() returns and the `finally` in
        start() finalizes as usual.
        """
        budget = self._max_call_duration_seconds
        if not budget:
            return None

        async def _guard() -> None:
            await asyncio.sleep(budget)
            logger.warning(
                "call_max_duration_reached",
                call_id=str(self.call_id),
                seconds=budget,
            )
            # Recorded before the hangup: _finalize_call reads the event log to
            # derive ended_reason, and this is the only trace of why.
            await self._log_event(
                CallEventType.CALL_MAX_DURATION_REACHED,
                {"max_call_duration_seconds": budget},
            )
            if self._task is not None:
                await self._task.cancel()

        return asyncio.create_task(_guard())

    async def _finalize_call(self) -> None:
        """Finalize the call on the completing edge of the pipeline.

        Transport-agnostic: this is the only place that reliably runs for a
        caller-initiated hangup (inbound Twilio never gets a /status callback;
        WebRTC/WhatsApp have none at all). Failed when an error ended the
        pipeline, completed otherwise.

        An eval has no call to finalize, and must not dispatch `call.ended` to
        subscribers for a conversation that was never a call.
        """
        if not self._call_context.records:
            return
        await finalize_call(
            self._call_context.session_factory,
            self._call_context.call_id,
            failed=self._error is not None,
        )

    async def stop(self) -> None:
        """Gracefully stop the pipeline."""
        if self._task is not None:
            await self._task.cancel()
        self._running = False

    async def _update_call_status(self, status: CallStatus) -> None:
        """Bridge pipeline lifecycle to call state machine."""
        if not self._call_context.records:
            # An eval iteration has no `calls` row; the run row is its record.
            return
        try:
            async with self._call_context.session_factory() as session:
                from turncall.storage.repositories import call_repo

                # Stamp started_at from the pipeline itself rather than relying on
                # the Twilio status callback (which may not be configured, can fail
                # signature, and doesn't exist for WebRTC/WhatsApp).
                started_at = (
                    datetime.now(UTC) if status == CallStatus.IN_PROGRESS else None
                )
                await call_repo.update_call_status(
                    session,
                    self._call_context.call_id,
                    status=status.value,
                    started_at=started_at,
                )
                await session.commit()
        except Exception:
            logger.exception(
                "call_status_update_error",
                call_id=str(self.call_id),
                status=status.value,
            )

    async def _log_event(self, event_type: CallEventType, payload: dict) -> None:
        """Log a call event to the database and dispatch webhook. None in an
        eval, which has no call row to hang it off (ADR-0018)."""
        if not self._call_context.records:
            return
        await log_call_event(self._call_context, event_type, payload)

    async def _record_error(self, stage: str, error: object, **detail: Any) -> None:
        """Keep the first error that ends the call, on its event log too."""
        if self._error is not None or not self._call_context.records:
            return
        self._error = readable_error(error)
        await self._log_error(stage, self._error, **detail)

    async def _log_error(self, stage: str, error: str, **detail: Any) -> None:
        """An `error.raised` on the call's event log, failing nothing itself."""
        await self._log_event(
            CallEventType.ERROR_RAISED, {"stage": stage, "error": error, **detail}
        )


# Provider SDKs put the whole request in their message (Deepgram: every header,
# the token redacted), which buries the one sentence a person needs.
_REQUEST_HEADERS = re.compile(r"headers: \{.*?\}, ")


# Enough to say why an iteration went wrong without a runaway provider
# filling the eval's results entry.
_MAX_PIPELINE_ERRORS = 5

_KEY_REFUSED = (ErrorCategory.AUTHENTICATION, ErrorCategory.AUTHORIZATION)

# What an S2S model is asked on the first idle strike; it words the check-in.
_S2S_CHECK_IN = "The caller has gone quiet. Briefly check whether they are still there."


def provider_of(processor: object) -> str | None:
    """The vendor a pipecat service belongs to, read off its module
    (`pipecat.services.deepgram.stt` -> `deepgram`); None for anything else.

    The nearest pipecat vendor class in its MRO, so a TurnCall subclass of a
    vendor's service (Grok's key-aware one) still names the vendor; a subclass
    of a vendor-neutral base (`pipecat.services.llm_service`) names none. A
    class naming its own `vendor` wins: Eleven Realtime is pipecat's OpenAI
    Realtime service at ElevenLabs.
    """
    vendor = getattr(type(processor), "vendor", None)
    if isinstance(vendor, str):
        return vendor
    for cls in type(processor).__mro__:
        parts = cls.__module__.split(".")
        if parts[:2] == ["pipecat", "services"] and len(parts) > 3:
            return parts[2]
    return None


def readable_error(error: object) -> str:
    """An error as the call's event log keeps it: the reason, not the request."""
    return _REQUEST_HEADERS.sub("", str(error))[:500]


def frame_error(frame: ErrorFrame) -> str:
    """What an `ErrorFrame` says, with the provider's reason when pipecat
    wrapped it (#520).

    pipecat's message can be its own sentence, with the provider's on the
    exception: Gemini Live gives up with "Max consecutive failures (3)
    reached", Gemini's 1008 close reason (the model it cannot find) only on
    `frame.exception`. Both, then, unless the message already says it.
    """
    error = str(frame.error)
    reason = str(frame.exception or "")
    if reason and reason not in error:
        error = f"{error}: {reason}"
    return readable_error(error)


async def log_call_event(
    call_context: CallContext, event_type: CallEventType, payload: dict
) -> None:
    """Log a call event to the database and dispatch webhook. Never raises."""
    try:
        from turncall.events.emit import emit_call_event, redact

        # Before the session: no detector wait inside a transaction (events/emit).
        redacted = await redact(
            call_context.project_id,
            event_type,
            payload,
            sessions=call_context.session_factory,
        )
        async with call_context.session_factory() as session:
            await emit_call_event(
                session,
                call_id=call_context.call_id,
                project_id=call_context.project_id,
                event_type=event_type,
                payload=redacted,
            )
            await session.commit()
    except Exception:
        logger.exception("call_event_log_error", call_id=str(call_context.call_id))


async def finalize_call(session_factory: Any, call_id: UUID, *, failed: bool) -> None:
    """Set the terminal status, ended_at and duration, then dispatch
    `call.ended` + post-call analysis.

    The carrier's status callback and the end API end calls too, and
    whichever does first sets the status (#328). On a call a pipeline runs
    they defer post-call processing to it, which reads the transcript only
    now that its last lines are stored (#356): so this starts it when it ended
    the call, or when they did and deferred it — never on a call they ended
    without deferring (unanswered, or ended by a replica on an older release,
    which started it itself). `start_post_call` starts it once.
    """
    from turncall.services.call_analysis_trigger import start_post_call
    from turncall.storage.repositories import call_repo

    async with session_factory() as session:
        call = await call_repo.get_call_by_id(session, call_id)
        if not call:
            return

        ended_at = datetime.now(UTC)
        duration_ms = None
        if call.started_at is not None:
            duration_ms = int((ended_at - call.started_at).total_seconds() * 1000)
        status = CallStatus.FAILED if failed else CallStatus.COMPLETED
        ended = await call_repo.mark_call_ended(
            session,
            call_id,
            status=status.value,
            ended_at=ended_at,
            duration_ms=duration_ms,
        )
        await start_post_call(session_factory, session, call, deferred=ended is None)


def _speaks_to_a_peer(transport: object) -> bool:
    """A WebRTC transport (browser, WhatsApp voice): its peer connects after
    the pipeline starts. A carrier's media stream is open before it does."""
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    return isinstance(transport, SmallWebRTCTransport)


async def fail_unstarted_call(call_context: CallContext, error: BaseException) -> None:
    """A call whose pipeline never ran: failed, with why, and `call.ended`.

    No CallSession exists to finalize it, so without this the row sat at its
    initial status and subscribers heard nothing. Never raises — the caller is
    already handling the original error.
    """
    if not call_context.records:
        return
    try:
        await log_call_event(
            call_context,
            CallEventType.ERROR_RAISED,
            {
                "stage": "pipeline_build",
                "error": readable_error(error),
                **(
                    {"missing_keys": error.accounts}
                    if isinstance(error, MissingProviderKeyError)
                    else {}
                ),
            },
        )
        await finalize_call(
            call_context.session_factory, call_context.call_id, failed=True
        )
    except Exception:
        logger.exception("call_fail_record_error", call_id=str(call_context.call_id))
