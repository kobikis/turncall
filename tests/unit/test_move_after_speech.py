"""A move costs no extra inference (#445): `MoveAfterSpeech`, frame by frame.

The processor sits right after the LLM. A response that spoke and held only
moves gets no inference for them; everything else is pipecat's, which since
1.18 runs the LLM once when the last call of a response's group settles
(`test_pipecat_parallel_tool_grouping.py`, #570). So the rule is read where it
matters: how many times pipecat's own assistant aggregator, behind the
processor, runs the LLM. `properties.run_llm` is asserted only where the
processor itself decides or must leave a result alone.
"""

import pytest
from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.tests.utils import SleepFrame, run_test

from turncall.orchestrator.procedures import MoveAfterSpeech

pytestmark = pytest.mark.unit

MOVE = "move_to_step"


_GROUP = "response-1"


def _started(*calls: tuple[str, str]) -> FunctionCallsStartedFrame:
    """The response's calls, as pipecat's LLM service reports them: one group."""
    return FunctionCallsStartedFrame(
        group_id=_GROUP,
        function_calls=[
            FunctionCallFromLLM(
                function_name=name,
                tool_call_id=call_id,
                arguments={},
                context=LLMContext(),
            )
            for name, call_id in calls
        ],
    )


def _result(
    name: str, call_id: str, properties: FunctionCallResultProperties | None = None
) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name=name,
        tool_call_id=call_id,
        arguments={},
        result='{"success": true}',
        properties=properties,
    )


def _response(*texts: str) -> list:
    return [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(t) for t in texts),
        LLMFullResponseEndFrame(),
    ]


async def _run_llm(frames: list) -> dict[str, bool | None]:
    """Each result's `run_llm` as it leaves the processor, by call id."""
    down, _up = await run_test(MoveAfterSpeech(), frames_to_send=frames)
    return {
        f.tool_call_id: (f.properties.run_llm if f.properties else None)
        for f in down
        if isinstance(f, FunctionCallResultFrame)
    }


def _in_progress(frame: FunctionCallsStartedFrame) -> list[FunctionCallInProgressFrame]:
    return [
        FunctionCallInProgressFrame(
            function_name=c.function_name,
            tool_call_id=c.tool_call_id,
            arguments={},
            cancel_on_interruption=True,
            group_id=frame.group_id,
        )
        for c in frame.function_calls
    ]


async def _inferences(frames: list) -> int:
    """How many times the LLM runs for these frames: the processor in front of
    pipecat's assistant aggregator, which each call is put in progress for as
    pipecat's LLM does right after announcing it."""
    sent: list = []
    for frame in frames:
        sent.append(frame)
        if isinstance(frame, FunctionCallsStartedFrame):
            sent.extend(_in_progress(frame))
    pair = LLMContextAggregatorPair(LLMContext())
    pipeline = Pipeline([MoveAfterSpeech(), pair.assistant()])
    _down, up = await run_test(pipeline, frames_to_send=[*sent, SleepFrame(sleep=0.2)])
    return len([f for f in up if isinstance(f, LLMContextFrame)])


async def test_a_move_beside_speech_asks_for_no_inference():
    frames = [
        *_response("That's the internet light."),
        _started((MOVE, "m1")),
        _result(MOVE, "m1"),
    ]
    assert await _run_llm(frames) == {"m1": False}
    assert await _inferences(frames) == 0


async def test_a_move_with_no_speech_asks_for_one():
    frames = [*_response(), _started((MOVE, "m1")), _result(MOVE, "m1")]
    assert await _inferences(frames) == 1


async def test_whitespace_or_unspoken_text_is_not_speech():
    unspoken = LLMTextFrame("Not for the caller.")
    unspoken.skip_tts = True
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("  "),
        unspoken,
        LLMFullResponseEndFrame(),
        _started((MOVE, "m1")),
        _result(MOVE, "m1"),
    ]
    assert await _inferences(frames) == 1


async def test_speech_from_an_earlier_response_does_not_count():
    frames = [
        *_response("Which lights are on?"),
        *_response(),
        _started((MOVE, "m1")),
        _result(MOVE, "m1"),
    ]
    assert await _inferences(frames) == 1


async def test_beside_another_tool_only_the_last_result_asks():
    # The move settles first, as a sync built-in beside a webhook does.
    frames = [
        *_response("Let me look at your router."),
        _started((MOVE, "m1"), ("router_status", "t1")),
        _result(MOVE, "m1"),
        _result("router_status", "t1"),
    ]
    assert await _inferences(frames) == 1


async def test_beside_another_tool_that_settled_first():
    frames = [
        *_response("Let me look at your router."),
        _started((MOVE, "m1"), ("router_status", "t1")),
        _result("router_status", "t1"),
        _result(MOVE, "m1"),
    ]
    assert await _inferences(frames) == 1


async def test_two_moves_beside_speech_ask_for_none():
    frames = [
        *_response("Okay."),
        _started((MOVE, "m1"), (MOVE, "m2")),
        _result(MOVE, "m1"),
        _result(MOVE, "m2"),
    ]
    assert await _run_llm(frames) == {"m1": False, "m2": False}
    assert await _inferences(frames) == 0


async def test_a_response_with_no_move_is_left_to_pipecat():
    frames = [
        *_response("Let me look."),
        _started(("router_status", "t1")),
        _result("router_status", "t1"),
    ]
    assert await _run_llm(frames) == {"t1": None}


async def test_a_tools_own_choice_is_kept():
    # `load_skill` asks for its inference itself, after its switch.
    own = FunctionCallResultProperties(run_llm=False)
    frames = [
        *_response(),
        _started((MOVE, "m1"), ("load_skill", "s1")),
        _result(MOVE, "m1"),
        _result("load_skill", "s1", own),
    ]
    assert await _run_llm(frames) == {"m1": None, "s1": False}
    assert await _inferences(frames) == 0


async def test_a_tool_that_asks_for_its_inference_gets_it():
    own = FunctionCallResultProperties(run_llm=True)
    frames = [
        *_response("Let me load that."),
        _started((MOVE, "m1"), ("load_skill", "s1")),
        _result("load_skill", "s1", own),
        _result(MOVE, "m1"),
    ]
    assert await _inferences(frames) == 1


async def test_other_properties_survive():
    async def updated() -> None:
        return None

    frames = [
        *_response("Okay."),
        _started((MOVE, "m1")),
        _result(MOVE, "m1", FunctionCallResultProperties(on_context_updated=updated)),
    ]
    down, _up = await run_test(MoveAfterSpeech(), frames_to_send=frames)
    [result] = [f for f in down if isinstance(f, FunctionCallResultFrame)]
    assert result.properties.run_llm is False
    assert result.properties.on_context_updated is updated


async def test_the_result_keeps_its_identity():
    # Decided in place: a rebuilt frame would be a new frame to every
    # observer, with a new id and none of the original's metadata.
    sent = _result(MOVE, "m1")
    sent.metadata["mark"] = "kept"
    frames = [*_response("Okay."), _started((MOVE, "m1")), sent]
    down, _up = await run_test(MoveAfterSpeech(), frames_to_send=frames)
    [result] = [f for f in down if isinstance(f, FunctionCallResultFrame)]
    assert result.id == sent.id
    assert result.metadata == {"mark": "kept"}
    assert result.properties.run_llm is False


async def test_a_cancelled_sibling_does_not_hold_the_last_result():
    # A barge-in cancels the lookup; the async tool settles after it and is
    # then the response's last call, so it asks for the inference.
    frames = [
        *_response(),
        _started((MOVE, "m1"), ("router_status", "t1"), ("slow_lookup", "a1")),
        _result(MOVE, "m1"),
        FunctionCallCancelFrame(function_name="router_status", tool_call_id="t1"),
        _result("slow_lookup", "a1"),
    ]
    assert await _inferences(frames) == 1


async def test_an_interruption_forgets_the_unsettled_calls():
    # What is still unsettled after a barge-in is pipecat's to decide, and
    # nothing is kept for a call that will never settle.
    processor = MoveAfterSpeech()
    frames = [
        *_response(),
        _started((MOVE, "m1"), ("router_status", "t1")),
        InterruptionFrame(),
        _result("router_status", "t1"),
    ]
    down, _up = await run_test(processor, frames_to_send=frames)
    [result] = [f for f in down if isinstance(f, FunctionCallResultFrame)]
    assert result.properties is None
    assert processor.unsettled == 0


async def test_a_cancelled_call_is_forgotten():
    processor = MoveAfterSpeech()
    frames = [
        *_response(),
        _started((MOVE, "m1")),
        FunctionCallCancelFrame(function_name=MOVE, tool_call_id="m1"),
    ]
    await run_test(processor, frames_to_send=frames)
    assert processor.unsettled == 0
