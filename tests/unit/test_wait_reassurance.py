"""`wait_reassurance` (#505): its defaults and where agent acceptance lets it run.

It runs on an `llm` the call builds — cascade's, and gpt-live-1's client
delegate (#506) — and is refused on every other S2S agent, whatever the
origin, with the API's words.
"""

import inspect
from typing import Any

import pytest
from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension

from tests.acceptance_support import accepted, refused
from turncall.domain.models import AgentConfig
from turncall.orchestrator.wait_reassurance import S2S_REFUSAL

pytestmark = pytest.mark.unit

ON = {"enabled": True}
END_CALL = {"name": "end_call", "description": "End", "parameters_schema": {}}


def test_it_is_off_by_default_at_pipecats_own_interval():
    default = AgentConfig().wait_reassurance
    pipecat_default = (
        inspect.signature(WaitReassuranceLLMExtension)
        .parameters["interval_secs"]
        .default
    )

    assert default.enabled is False
    assert default.interval_secs == pipecat_default


async def test_a_cascade_agent_takes_it():
    agent = await accepted({"wait_reassurance": {"enabled": True, "interval_secs": 5}})

    assert agent.config.wait_reassurance.interval_secs == 5


async def test_gpt_live_1_with_a_client_delegate_takes_it():
    await accepted(
        {
            "pipeline_mode": "s2s",
            "s2s": {"provider": "openai_live"},
            "tools": [END_CALL],
            "wait_reassurance": ON,
        }
    )


async def test_an_inline_tool_mode_knowledge_base_brings_the_delegate_too():
    await accepted(
        {
            "pipeline_mode": "s2s",
            "s2s": {"provider": "openai_live"},
            "knowledge_bases": [
                {
                    "knowledge_base_id": "00000000-0000-0000-0000-000000000001",
                    "mode": "tool",
                }
            ],
            "wait_reassurance": ON,
        }
    )


@pytest.mark.parametrize(
    "s2s",
    [
        {"provider": "openai"},
        {"provider": "google"},
        {"provider": "aws"},
        {"provider": "xai"},
        {"provider": "elevenlabs"},
        {"provider": "openai_live"},
    ],
)
async def test_any_other_s2s_agent_is_refused(s2s: dict[str, Any]):
    refusal = await refused(
        {"pipeline_mode": "s2s", "s2s": s2s, "wait_reassurance": ON}
    )

    assert (refusal.field, refusal.reason) == ("wait_reassurance", S2S_REFUSAL)


async def test_off_it_is_never_refused():
    await accepted(
        {
            "pipeline_mode": "s2s",
            "s2s": {"provider": "openai"},
            "wait_reassurance": {"enabled": False},
        }
    )


@pytest.mark.parametrize("interval", [0, 0.5, 301])
async def test_an_inline_interval_out_of_range_is_refused(interval: float):
    refusal = await refused(
        {"wait_reassurance": {"enabled": True, "interval_secs": interval}}
    )

    assert refusal.field == "wait_reassurance.interval_secs"
