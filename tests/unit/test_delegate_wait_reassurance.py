"""Wait reassurance on gpt-live-1's client delegate (#506).

Driven through the pieces a call runs: the S2S pipeline the factory builds for
an `openai_live` agent with tools and `wait_reassurance` on — its real user
aggregator in front of its real gpt-live-1 service — under pipecat's worker
runner, so the delegate's real `BackendLLMWorker` runs as the service's child.
Faked: gpt-live-1's socket (what it is sent is recorded; the delegation event
is handed in as the server would send it) and the delegate's model, a scripted
LLM service that calls a slow tool, answers the waiting prompt as told, and
answers the tool's result. Timeouts are shrunk below the API's bounds to keep
the test quick.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.live import events
from pipecat.turns.wait_reassurance.llm_extension import (
    WAIT_REASSURANCE_INSTRUCTION,
    WAIT_REASSURANCE_SILENT_MARK,
)
from pipecat.workers.runner import WorkerRunner

from tests.conftest import creds
from turncall.domain.models import AgentConfig, WaitReassuranceConfig
from turncall.orchestrator.delegate_reassurance import spoken_line
from turncall.orchestrator.delegation_events import DelegationTrackingLiveService
from turncall.orchestrator.pipeline_factory import CallContext, create_pipeline

pytestmark = pytest.mark.unit

_INTERVAL = 0.3
_IDLE = 0.5
_BOOK = {
    "name": "book_table",
    "description": "Book a table at the restaurant.",
    "parameters_schema": {"type": "object", "properties": {}},
    "webhook_url": "https://example.com/book",
}
_ANSWER = ">> Booked for eight."


class _Delegate(LLMService):
    """The delegate's model: the request calls `book_table`, the waiting prompt
    gets `reassurance`, the tool's result gets the answer. With `think` set,
    its first run stays open until it is set, then answers without a tool."""

    def __init__(self, reassurance: str, think: asyncio.Event | None = None) -> None:
        super().__init__()
        self.reassurance = reassurance
        self.think = think
        self.contexts: list[list[Any]] = []

    async def process_frame(self, frame: Any, direction: Any) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        messages = list(frame.context.messages)
        self.contexts.append(messages)
        last = messages[-1]
        # A result lands in place of its placeholder, so the model sees it
        # wherever the prompts it was asked since stand.
        result = any(
            m.get("role") == "tool" and m.get("content") != "IN_PROGRESS"
            for m in messages
        )
        await self.push_frame(LLMFullResponseStartFrame())
        if result:
            await self.push_frame(LLMTextFrame(text=_ANSWER))
        elif last.get("role") == "developer":
            await self.push_frame(LLMTextFrame(text=self.reassurance))
        elif self.think is not None:
            await self.think.wait()
            await self.push_frame(LLMTextFrame(text=_ANSWER))
        else:
            await self.run_function_calls(
                [FunctionCallFromLLM("book_table", "t1", {}, frame.context)]
            )
        await self.push_frame(LLMFullResponseEndFrame())


@dataclass
class _Call:
    """What one delegation did, seen from the call's side."""

    said: list[str] = field(default_factory=list)  # commentary gpt-live-1 was given
    waiting: int = 0  # user waiting the aggregator reported
    idle_while_delegating: int = 0  # idle reported mid-delegation: the #257 hold
    outcomes: list[str] = field(default_factory=list)
    delegate: _Delegate | None = None


def _agent(reassure: bool) -> AgentConfig:
    agent = AgentConfig.model_validate(
        {
            "pipeline_mode": "s2s",
            "s2s": {"provider": "openai_live"},
            "tools": [_BOOK],
            "user_idle_timeout_ms": int(_IDLE * 1000),
        }
    )
    # Below the API's 1 s floor, for speed.
    settings = WaitReassuranceConfig.model_construct(
        enabled=reassure, interval_secs=_INTERVAL
    )
    return agent.model_copy(update={"wait_reassurance": settings})


def _build(agent: AgentConfig, delegate: _Delegate) -> tuple[Any, Any]:
    context = CallContext(
        call_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        call_sid="CA1",
        stream_sid="MZ1",
        session_factory=None,
    )
    with patch(
        "turncall.orchestrator.pipeline_factory._create_llm_stage",
        return_value=delegate,
    ):
        pipeline = create_pipeline(
            config=agent,
            transport=MagicMock(),
            call_context=context,
            pipecat_settings=SimpleNamespace(),
            credentials=creds("sk-test"),
        )
    processors = pipeline.processors
    aggregator = next(p for p in processors if isinstance(p, LLMUserAggregator))
    live = next(p for p in processors if isinstance(p, DelegationTrackingLiveService))
    return aggregator, live


async def _delegate_once(
    *, reassure: bool, reassurance: str, tool_secs: float, think: bool = False
) -> _Call:
    seen = _Call()
    thinking = asyncio.Event() if think else None
    delegate = seen.delegate = _Delegate(reassurance, thinking)
    aggregator, live = _build(_agent(reassure), delegate)
    released = asyncio.Event()

    async def _book(params: Any) -> None:
        await released.wait()
        await params.result_callback({"booked": True})

    delegate.register_function("book_table", _book)

    async def _send(event: Any) -> None:
        if isinstance(event, events.SessionCommentaryAppendEvent):
            seen.said.append(event.content)

    async def _connect() -> None:
        await live._attach_backend()

    live.send_client_event = _send
    live._connect = _connect

    @aggregator.event_handler("on_user_waiting")
    async def _waiting(*_: Any) -> None:
        seen.waiting += 1

    @aggregator.event_handler("on_user_turn_idle")
    async def _idle(*_: Any) -> None:
        seen.idle_while_delegating += live.delegating

    @live.event_handler("on_delegation_completed")
    async def _done(_live: Any, payload: dict[str, Any]) -> None:
        seen.outcomes.append(payload["outcome"])

    worker = PipelineWorker(Pipeline([aggregator, live]), params=PipelineParams())
    runner = WorkerRunner()
    await runner.add_workers(worker)

    async def _drive() -> None:
        try:
            await asyncio.wait_for(live._backend_attached.wait(), 5)
            # gpt-live-1 says "one moment" and stops; then it hands the work over.
            await live.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
            await live._handle_server_event(
                events.SessionDelegationCreatedEvent(
                    type="session.delegation.created",
                    delegation=events.DelegationMetadata(id="d1", target="client"),
                )
            )
            await asyncio.sleep(tool_secs)
            if thinking is not None:
                thinking.set()
            released.set()
            for _ in range(100):
                if not live.delegating:
                    break
                await asyncio.sleep(0.05)
            assert not live.delegating, "the delegation never ended"
        finally:
            await worker.cancel()

    drive = asyncio.create_task(_drive())
    await asyncio.wait_for(runner.run(), 15)
    await drive
    return seen


async def test_a_long_delegation_is_reassured_in_the_delegates_words() -> None:
    seen = await _delegate_once(
        reassure=True, reassurance=">> Still checking the tables.", tool_secs=1.0
    )

    # The caller hears the delegate's line, then its answer, never the mark.
    assert seen.said[0] == "Still checking the tables."
    assert seen.said[-1] == "Booked for eight."
    # User waiting, never idle, while the delegate worked: no strike, no hold.
    assert seen.waiting >= 1
    assert seen.idle_while_delegating == 0
    # A reassurance is not the answer: the delegation is answered by its result.
    assert seen.outcomes == ["answered"]
    # pipecat's own instruction, and the line kept for the next to differ from.
    assert seen.delegate is not None
    instruction = WAIT_REASSURANCE_INSTRUCTION.format(mark=WAIT_REASSURANCE_SILENT_MARK)
    assert instruction in seen.delegate._settings.system_instruction
    final = seen.delegate.contexts[-1]
    assert {
        "role": "assistant",
        "content": ">> Still checking the tables.",
    } in final


@pytest.mark.parametrize("silence", ["∅", ">> ∅"])
async def test_silence_says_nothing_and_asks_again_next_interval(silence: str) -> None:
    seen = await _delegate_once(reassure=True, reassurance=silence, tool_secs=1.2)

    assert seen.said == ["Booked for eight."]
    # Each silence starts the interval over, so the delegate is asked again.
    asked = [c for c in seen.delegate.contexts if c[-1].get("role") == "developer"]
    assert len(asked) >= 2
    assert seen.waiting >= 2
    assert seen.idle_while_delegating == 0


async def test_a_delegate_still_writing_is_not_asked() -> None:
    """Asked mid-run, its reassurance would follow the answer it was writing."""
    seen = await _delegate_once(
        reassure=True, reassurance=">> Still at it.", tool_secs=1.0, think=True
    )

    asked = [c for c in seen.delegate.contexts if c[-1].get("role") == "developer"]
    assert asked == []
    assert seen.said == ["Booked for eight."]
    assert seen.waiting >= 2  # each skipped ask starts the interval over
    assert seen.idle_while_delegating == 0


async def test_without_it_the_257_hold_answers_the_silence_alone() -> None:
    """Off, a delegation is not announced: pipecat's idle timer fires mid-
    delegation and the hold (`CallSession._arm_idle_guard`) makes it no strike;
    no waiting is timed and the delegate is never asked."""
    seen = await _delegate_once(
        reassure=False, reassurance=">> Still at it.", tool_secs=1.0
    )

    assert seen.said == ["Booked for eight."]
    assert seen.waiting == 0
    assert seen.idle_while_delegating == 1
    instruction = WAIT_REASSURANCE_INSTRUCTION.format(mark=WAIT_REASSURANCE_SILENT_MARK)
    assert instruction not in seen.delegate._settings.system_instruction


@pytest.mark.parametrize(
    ("reply", "line"),
    [
        (">> Still on it.", "Still on it."),
        ("Still on it.", "Still on it."),
        ("Checked two venues.\n>> Still looking.", "Still looking."),
        ("∅", None),
        (">> ∅", None),
        ("  >>  ∅ ", None),
        ("", None),
        (">>", None),
    ],
)
def test_what_a_reply_to_the_prompt_asks_be_said(reply: str, line: str | None) -> None:
    assert spoken_line(reply, WAIT_REASSURANCE_SILENT_MARK) == line


@pytest.mark.parametrize("reassure", [True, False])
def test_every_delegate_member_reassures_through_the_live_service(
    reassure: bool,
) -> None:
    """Built from the agent: each failover member of the delegate answers the
    live service, and the call's aggregator times user waiting at the
    interval; off, neither."""
    from turncall.orchestrator.delegate_reassurance import delegate_extensions

    agent = AgentConfig.model_validate(
        {
            "pipeline_mode": "s2s",
            "s2s": {"provider": "openai_live"},
            "tools": [_BOOK],
            "llm": {"failover": [{"provider": "anthropic"}]},
            "wait_reassurance": {"enabled": reassure, "interval_secs": 4},
        }
    )
    pipeline = create_pipeline(
        config=agent,
        transport=MagicMock(),
        call_context=MagicMock(is_eval=True),
        pipecat_settings=SimpleNamespace(),
        credentials=creds("sk-test", anthropic="sk-ant"),
    )
    live = next(
        p for p in pipeline.processors if isinstance(p, DelegationTrackingLiveService)
    )
    aggregator = next(
        p for p in pipeline.processors if isinstance(p, LLMUserAggregator)
    )
    extensions = delegate_extensions(live.delegate_llm)

    assert len(extensions) == (2 if reassure else 0)
    assert all(e.on_decided == live.relay_reassurance for e in extensions)
    assert aggregator._params.user_waiting_timeout == (4 if reassure else 0)


# --- pipecat's surface the delegate's reassurance reads (#521 review) ---------


def test_pipecats_extension_surface_is_still_there() -> None:
    """`DelegateWaitReassurance` reads its parent's prompt and silent mark,
    the service it is attached to and that service's queue; the live service
    reads pipecat's current delegation and the client delegate's worker. A
    bump that moves any of them should fail here, naming it, rather than leave
    a delegate that never reassures."""
    import inspect

    from pipecat.services.base_llm_extension import BaseLLMExtension
    from pipecat.services.openai.live.llm import ClientDelegation, OpenAILiveLLMService
    from pipecat.turns.wait_reassurance.llm_extension import (
        WAIT_REASSURANCE_PROMPT,
        WaitReassuranceLLMExtension,
    )
    from pipecat.workers.llm.backend_llm_worker import BackendLLMWorker

    extension = WaitReassuranceLLMExtension()
    assert extension._prompt == WAIT_REASSURANCE_PROMPT
    assert extension._silent_mark == WAIT_REASSURANCE_SILENT_MARK
    assert extension.attached_service is None  # known once a service sets it up
    assert isinstance(BaseLLMExtension.attached_service, property)
    assert callable(LLMService.has_queued_frame)
    init = inspect.getsource(OpenAILiveLLMService.__init__)
    assert "self._current_delegation" in init
    assert "self._delegation = delegation" in init
    assert "backend" in ClientDelegation.__dataclass_fields__
    assert callable(BackendLLMWorker.queue_frame)


async def test_dropping_the_start_frame_skips_only_the_worker_timeout() -> None:
    """The subclass answers pipecat's `StartFrame` without its parent: the one
    thing the parent does there is push the interval upstream to the worker's
    own aggregator, which hears no speech. Nothing it reads later is set
    there: the prompt and mark come from `__init__`, the attached service from
    the service registering its push handler."""
    from pipecat.frames.frames import StartFrame, UserWaitingTimeoutUpdateFrame
    from pipecat.turns.wait_reassurance.llm_extension import (
        WaitReassuranceLLMExtension,
    )

    from turncall.orchestrator.delegate_reassurance import DelegateWaitReassurance

    def pushed_on_start(extension: Any) -> list[tuple[Any, Any]]:
        pushed: list[tuple[Any, Any]] = []

        async def record(_ext: Any, frame: Any, direction: Any) -> None:
            pushed.append((frame, direction))

        extension.add_event_handler("on_push_frame", record)
        return pushed

    parent = WaitReassuranceLLMExtension(interval_secs=7)
    pushed = pushed_on_start(parent)
    before = dict(vars(parent))
    await parent.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    [(frame, direction)] = pushed
    assert isinstance(frame, UserWaitingTimeoutUpdateFrame)
    assert (frame.timeout, direction) == (7, FrameDirection.UPSTREAM)
    assert vars(parent) == before

    ours = DelegateWaitReassurance(interval_secs=7)
    pushed = pushed_on_start(ours)
    await ours.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    assert pushed == []
