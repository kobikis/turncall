"""Wait reassurance on gpt-live-1's client delegate (#506).

A delegation is work the caller waits on, as an async tool is on cascade
(#505). The delegate is the agent's own `llm`, so pipecat's wait-reassurance
extension goes on it, every failover member, and the delegate decides: one
short line about the work it is doing, or the silent mark. But the delegate
runs in pipecat's backend worker, outside the call's pipeline, where nothing
times the caller's silence and nothing it says reaches the caller but through
gpt-live-1. So the parts are joined by hand:

- The live service announces each run of client delegations as background
  work (`DelegationTrackingLiveService`), and the call's user aggregator times
  user waiting at `interval_secs` — pipecat's waiting timer, not the idle one,
  so the silence is never a strike and the #257 hold is not reached.
- Its `UserWaitingFrame` is handed to the delegate's worker while a
  delegation runs, where this extension asks the model as pipecat's does.
- The reply is read here, whole, and kept out of the worker's outputs: a
  reassurance is not the delegation's answer (`answered` stays false), and
  the delegate's own convention would otherwise turn `>> ∅` into a spoken
  "∅" or leave an unmarked line unsaid. `on_decided` hands the live service
  the line to relay as commentary, or None for silence, on which the call's
  waiting timer starts over. A spoken line joins the delegate's context, so
  the next one can be worded differently.

The delegate is asked only between its runs (waiting on a tool, typically):
asked mid-run, its reassurance would follow the answer it was writing.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    BackgroundWorkFinishedFrame,
    BackgroundWorkStartedFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerResponseFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    StartFrame,
    UserWaitingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.turns.wait_reassurance.llm_extension import (
    WAIT_REASSURANCE_SILENT_MARK,
    WaitReassuranceLLMExtension,
)
from pipecat.workers.llm.backend_llm_worker import SPOKEN_MARK

from turncall.orchestrator.llm_failover import failover_members

# Where a reply's spoken part starts: the first line opening with the mark,
# as the worker reads its turns.
_SPOKEN_LINE = re.compile(rf"(?m)^[ \t]*{re.escape(SPOKEN_MARK)}[ \t]*")

Decided = Callable[[str | None], Awaitable[None]]

# The background work a run of client delegations is announced as.
DELEGATION_WORK = "openai_live_delegation"


class DelegateWaitReassurance(WaitReassuranceLLMExtension):
    """pipecat's wait reassurance, answering the call rather than the worker.

    Its instruction and prompt are pipecat's. `on_decided` is set by the live
    service it reports to (`wire_delegate_reassurance`).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.on_decided: Decided | None = None
        # The prompt's opening, which marks the run that answers it.
        self._opening = self._prompt.split("{", 1)[0]
        self._in_response = False
        # The delegate's context, as its last run saw it, and how many prompts
        # it held when the model was last asked: the run whose context holds
        # more is the one answering. Not "ends with the prompt": a tool result
        # lands in place, before a prompt left unanswered.
        self._context: Any = None
        self._asked_after: int | None = None
        # Whether the run starting next, and the one under way, answer the prompt.
        self._next_reassures = False
        self._reassuring = False
        self._said = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, StartFrame):
            # The interval is timed in the call's pipeline; the worker's own
            # aggregator, which hears no speech, must not time it too.
            return
        if isinstance(frame, UserWaitingFrame):
            if self._busy:
                await self._decide(None)
                return
            self._asked_after = self._prompts(self._context)
        elif isinstance(frame, LLMContextFrame):
            self._context = frame.context
            asked = self._asked_after
            if asked is not None and self._prompts(frame.context) > asked:
                self._asked_after = None
                self._next_reassures = True
        elif isinstance(frame, InterruptionFrame):
            # The run under way is cancelled, ended or not; so is one asked for.
            self._in_response = self._reassuring = False
            self._asked_after = None
        await super().process_frame(frame, direction)

    async def filter_push_frame(
        self, frame: Frame, direction: FrameDirection
    ) -> list[Frame]:
        if isinstance(frame, LLMFullResponseStartFrame):
            self._in_response = True
            self._reassuring, self._next_reassures = self._next_reassures, False
            self._said = ""
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._in_response = False
            if self._reassuring:
                self._reassuring = False
                return [frame, *await self._reassurance_ended()]
        elif (
            self._reassuring
            and isinstance(frame, LLMTextFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            self._said += frame.text
            return []
        return await super().filter_push_frame(frame, direction)

    @property
    def _busy(self) -> bool:
        """A run is under way or queued: its reply comes first."""
        service = self.attached_service
        queued = service is not None and service.has_queued_frame(LLMContextFrame)
        return self._in_response or queued

    def _prompts(self, context: Any) -> int:
        """How many waiting prompts `context` holds."""
        messages = context.messages if context is not None else []
        return sum(
            1
            for m in messages
            if isinstance(m, dict)
            and isinstance(m.get("content"), str)
            and m["content"].startswith(self._opening)
        )

    async def _reassurance_ended(self) -> list[Frame]:
        line = spoken_line(self._said, self._silent_mark)
        await self._decide(line)
        if line is None:
            return []
        # What it said stays in its context, as a spoken line does on cascade.
        said = {"role": "assistant", "content": self._said.strip()}
        return [LLMMessagesAppendFrame(messages=[said], run_llm=False)]

    async def _decide(self, line: str | None) -> None:
        if self.on_decided is not None:
            await self.on_decided(line)


def spoken_line(reply: str, silent_mark: str) -> str | None:
    """What a reply to the waiting prompt asks the caller be told, or None.

    The delegate's convention marks a spoken message with `>>`; a reply to
    the prompt is spoken either way, so the mark is dropped, and a marked part
    after a note is what is said. The silent mark, after the spoken mark or
    not, is silence.
    """
    match = _SPOKEN_LINE.search(reply)
    line = (reply[match.end() :] if match else reply).strip()
    if not line or line.startswith(silent_mark):
        return None
    return line


def delegate_extensions(llm: Any) -> list[DelegateWaitReassurance]:
    """The delegate's extensions, one per failover member, if it reassures."""
    found = (m.get_extension(DelegateWaitReassurance) for m in failover_members(llm))
    return [e for e in found if e is not None]


def wire_delegate_reassurance(live: Any, delegate: Any | None, settings: Any) -> float:
    """Join a reassuring delegate, if the call has one, to the live service
    that relays it.

    Returns the S2S user aggregator's `user_waiting_timeout`: `settings` (the
    agent's `wait_reassurance`) interval when the delegate reassures, else 0,
    off. Timed there, in front of gpt-live-1, since the delegate's extension
    sits in a worker outside the call's pipeline.
    """
    extensions = delegate_extensions(delegate.llm) if delegate is not None else []
    if not extensions:
        return 0
    for extension in extensions:
        extension.on_decided = live.relay_reassurance
    live.reassure_while_delegating()
    return settings.interval_secs


class ReassuranceRelay:
    """The live service's side of a reassuring delegate.

    It announces each run of client delegations as background work, so the
    call's user aggregator times the caller's silence as user waiting; hands
    that wait to the delegate while a delegation is current; and has what the
    delegate decided said, as commentary, or starts the wait over.

    `live` is the `DelegationTrackingLiveService` holding it, read through its
    `current_delegation`, `delegate_backend`, `ending`, `delegating` and
    `say_for`.
    """

    def __init__(self, live: Any) -> None:
        self._live = live
        # Whether a run of client delegations is announced as background
        # work, and the delegation the delegate was last asked about.
        self._announced = False
        self._asked_about: str | None = None

    async def delegation_created(self) -> None:
        if not self._announced:
            self._announced = True
            await self._live.broadcast_frame(
                BackgroundWorkStartedFrame, work_id=DELEGATION_WORK
            )

    async def none_left(self) -> None:
        """No client delegation is running or waiting any more."""
        if self._announced:
            self._announced = False
            await self._live.broadcast_frame(
                BackgroundWorkFinishedFrame, work_id=DELEGATION_WORK
            )

    async def caller_waiting(self, quiet_secs: float) -> None:
        """The caller has waited `interval_secs` on a delegation: the delegate decides."""
        live = self._live
        current = live.current_delegation
        backend = live.delegate_backend
        if live.ending:
            return
        if current is None or not hasattr(backend, "queue_frame"):
            # Waiting behind nothing it can ask about yet: start over.
            if live.delegating:
                await self._restart_wait()
            return
        self._asked_about = current.id
        await backend.queue_frame(UserWaitingFrame(quiet_secs=quiet_secs))

    async def decided(self, line: str | None) -> None:
        """The delegate's decision: `line` to say, as commentary, or silence.

        Dropped when the delegation it was asked about is over or answered,
        or the call is ending. Not an answer: `answered` stays as it was.
        """
        live = self._live
        current = live.current_delegation
        asked, self._asked_about = self._asked_about, None
        if live.ending:
            return
        if (
            line
            and current is not None
            and current.id == asked
            and not current.answered
        ):
            logger.info("wait_reassurance: relaying the delegate's line")
            await live.say_for(current.id, line)
            # gpt-live-1 speaking it starts the interval over.
            return
        logger.info("wait_reassurance: nothing to relay (silence, or too late)")
        if live.delegating:
            await self._restart_wait()

    async def _restart_wait(self) -> None:
        """Start the call's waiting interval over, as a reply left unspoken does."""
        mark = WAIT_REASSURANCE_SILENT_MARK
        await self._live.push_frame(
            LLMMarkerResponseFrame(
                raw=mark, marker=mark, kind="silent", markers=[mark]
            ),
            FrameDirection.UPSTREAM,
        )
