"""pipecat 1.18 groups the parallel tool calls of one response (#570, ADR-0037).

`FunctionCallsStartedFrame.group_id` (set by the LLM service while
`group_parallel_tools` is on, its default) names the calls of one response, and
the assistant aggregator runs the LLM once, when the last of them settles —
counting a sibling announced but not yet in progress. That is the rule
`MoveAfterSpeech` used to carry for a move beside a lookup, so it carries it no
more (see `test_move_after_speech.py` for what it still decides).

These run pipecat's own assistant aggregator, with no `MoveAfterSpeech`.
"""

import inspect

import pytest
from pipecat.frames.frames import (
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.services.llm_service import LLMService
from pipecat.tests.utils import SleepFrame, run_test

from turncall.domain.procedures import MOVE_TO_STEP

pytestmark = pytest.mark.unit

_GROUP = "response-1"


def _started(*calls: tuple[str, str], group: str | None = _GROUP):
    return FunctionCallsStartedFrame(
        function_calls=[
            FunctionCallFromLLM(
                function_name=name,
                tool_call_id=call_id,
                arguments={},
                context=LLMContext(),
            )
            for name, call_id in calls
        ],
        group_id=group,
    )


def _in_progress(name: str, call_id: str, group: str | None = _GROUP):
    return FunctionCallInProgressFrame(
        function_name=name,
        tool_call_id=call_id,
        arguments={},
        cancel_on_interruption=True,
        group_id=group,
    )


def _result(name: str, call_id: str):
    return FunctionCallResultFrame(
        function_name=name,
        tool_call_id=call_id,
        arguments={},
        result='{"success": true}',
    )


async def _inferences(frames: list) -> int:
    """How many times the aggregator asks the LLM to run."""
    pair = LLMContextAggregatorPair(LLMContext())
    _down, up = await run_test(
        pair.assistant(), frames_to_send=[*frames, SleepFrame(sleep=0.2)]
    )
    return len([f for f in up if isinstance(f, LLMContextFrame)])


async def test_a_move_beside_a_lookup_runs_the_llm_once():
    """The move settles before the lookup's in-progress frame has reached the
    aggregator: the case that ran the LLM twice before the group id."""
    frames = [
        _started((MOVE_TO_STEP, "m1"), ("router_status", "t1")),
        _in_progress(MOVE_TO_STEP, "m1"),
        _result(MOVE_TO_STEP, "m1"),
        _in_progress("router_status", "t1"),
        _result("router_status", "t1"),
    ]
    assert await _inferences(frames) == 1


async def test_a_lookup_settling_first_runs_the_llm_once():
    frames = [
        _started((MOVE_TO_STEP, "m1"), ("router_status", "t1")),
        _in_progress(MOVE_TO_STEP, "m1"),
        _in_progress("router_status", "t1"),
        _result("router_status", "t1"),
        _result(MOVE_TO_STEP, "m1"),
    ]
    assert await _inferences(frames) == 1


def test_the_llm_service_groups_by_default():
    """TurnCall never passes `group_parallel_tools`, so every LLM it builds
    groups; this fails if pipecat's default ever turns it off."""
    default = inspect.signature(LLMService.__init__).parameters["group_parallel_tools"]
    assert default.default is True
