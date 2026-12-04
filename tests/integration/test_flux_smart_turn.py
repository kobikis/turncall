"""Deepgram Flux following Smart Turn, at the API and on a call (#503).

`smart_turn_detection: true` on a `flux-*` model hands the turn to Smart Turn,
so a Flux model shares an STT failover group with any other model; a Flux
model that owns the turn (`false`, or an `eager_eot_threshold`) is still
refused in a mixed group — a 422 at the API here, and a call-init inline agent
refused at call-init (`test_build_takes_accepted_agent.py`, `flux_mixed`).

Seam A: the real app, stub providers, a fake carrier. The stub STT stands in
for every member of the group, so these prove what is accepted and that the
call runs on it; what Flux and Smart Turn do with a turn is driven on the
processors the pipeline builds, in `tests/unit/test_deepgram_flux.py`.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.harness import HARNESS_AGENT, Script, run_app
from tests.integration.test_call_init_project_scope import _ring_answered, _route
from tests.integration.test_text_session_variables import CallInitServer
from turncall.orchestrator.deepgram_flux import MIXED_FLUX_GROUP

pytestmark = pytest.mark.integration

FLUX_THEN_NOVA = {
    "provider": "deepgram",
    "model": "flux-general-en",
    "failover": [{"provider": "deepgram", "model": "nova-3-general"}],
}
FOLLOWING = {**HARNESS_AGENT, "stt": FLUX_THEN_NOVA, "smart_turn_detection": True}
SCRIPT = Script(caller=("A table for two.",), agent=("Hello.", "Booked."))


@pytest.mark.parametrize(
    "change",
    [
        {"smart_turn_detection": False},
        {
            "smart_turn_detection": True,
            "stt": {**FLUX_THEN_NOVA, "extra": {"eager_eot_threshold": 0.5}},
        },
    ],
    ids=["flux-owns", "eager-flux-owns"],
)
async def test_the_api_refuses_a_group_whose_flux_owns_the_turn(
    monkeypatch, change: dict[str, Any]
) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        r = await app.api.post(
            "/v1/agents",
            json={"name": "flux", "config": {**FOLLOWING, **change}},
        )

    assert r.status_code == 422, r.text
    assert MIXED_FLUX_GROUP in r.text


async def test_a_stored_flux_agent_following_smart_turn_answers_its_caller(
    monkeypatch, redis_env
) -> None:
    """Saved with its Nova backup, read back as saved, and its call runs:
    the caller's turn reaches the agent and is answered."""
    async with run_app(
        SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        agent_id = await app.create_agent(FOLLOWING)
        read = (await app.api.get(f"/v1/agents/{agent_id}")).json()["data"]
        number = await app.bind_number(agent_id)
        call = await _ring_answered(app, "twilio", number)
        await call.wait_for_agent_speech(1)
        await call.say()
        await call.wait_for_agent_speech(2)
        started = await app.sink.wait_for("call.started")
        await call.hang_up()
        await app.sink.wait_for("call.ended")
        events = (
            await app.api.get(
                f"/v1/calls/{started['call_id']}/events",
                params={"event_type": "transcript.final"},
            )
        ).json()["data"]

    assert read["config"]["smart_turn_detection"] is True
    assert read["config"]["stt"]["failover"][0]["model"] == "nova-3-general"
    said = [(e["payload"]["role"], e["payload"]["text"]) for e in events]
    assert ("customer", "A table for two.") in said
    assert ("assistant", "Booked.") in said


async def test_a_call_init_inline_flux_agent_following_smart_turn_runs(
    monkeypatch, redis_env
) -> None:
    """The same group from call-init passes agent acceptance and is answered."""
    async with (
        CallInitServer({"agent": FOLLOWING}) as server,
        run_app(
            SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        number = await _route(app, "twilio", server.url)
        call = await _ring_answered(app, "twilio", number)
        await call.wait_for_agent_speech(1)
        await call.hang_up()
        ended = await app.sink.wait_for("call.ended")

    assert len(server.requests) == 1
    assert ended["payload"]["status"] == "completed", ended
