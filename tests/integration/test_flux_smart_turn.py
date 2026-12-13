"""Deepgram Flux following Smart Turn, at the API and on a call (#503).

`stt.flux_turns: smart_turn` on a `flux-*` model hands the turn to Smart Turn,
so that Flux model shares an STT failover group with any other model. The
default, `flux`, is Flux owning the turn as before (#204) — whatever
`smart_turn_detection` says — and a group mixing it with other models is still
refused. A `smart_turn` that cannot run (no Flux model, Smart Turn off, an
`eager_eot_threshold`) is a 422 at the API and refuses a call-init inline
agent at call-init, in the same words.

Seam A: the real app, stub providers, a fake carrier. The stub STT stands in
for every member of the group, so these prove what is accepted and that the
call runs on it; what Flux and Smart Turn do with a turn is driven on the
processors the pipeline builds, in `tests/unit/test_deepgram_flux.py`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from loguru import logger

from tests.harness import HARNESS_AGENT, Script, run_app
from tests.integration.test_call_init_project_scope import (
    _calls,
    _ring_answered,
    _ring_refused,
    _route,
)
from tests.integration.test_text_session_variables import CallInitServer
from turncall.orchestrator.deepgram_flux import MIXED_FLUX_GROUP

pytestmark = pytest.mark.integration

FLUX_THEN_NOVA = {
    "provider": "deepgram",
    "model": "flux-general-en",
    "failover": [{"provider": "deepgram", "model": "nova-3-general"}],
}
FOLLOWING = {**HARNESS_AGENT, "stt": {**FLUX_THEN_NOVA, "flux_turns": "smart_turn"}}
SCRIPT = Script(caller=("A table for two.",), agent=("Hello.", "Booked."))

SMART_TURN_OFF = (
    {**FOLLOWING, "smart_turn_detection": False},
    "stt.flux_turns 'smart_turn' needs smart_turn_detection: true",
)
# (the config, what the 422 and the call-init refusal say)
REFUSED = {
    # The default: Flux owns the turn, `smart_turn_detection` (true) or not.
    "flux-owns": ({**HARNESS_AGENT, "stt": FLUX_THEN_NOVA}, MIXED_FLUX_GROUP),
    "smart-turn-off": SMART_TURN_OFF,
    "eager": (
        {
            **FOLLOWING,
            "stt": {**FOLLOWING["stt"], "extra": {"eager_eot_threshold": 0.5}},
        },
        "stt.flux_turns 'smart_turn' cannot take stt.extra.eager_eot_threshold",
    ),
    "not-flux": (
        {
            **HARNESS_AGENT,
            "stt": {"model": "nova-3-general", "flux_turns": "smart_turn"},
        },
        "stt.flux_turns 'smart_turn' is for a Deepgram Flux model",
    ),
}


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(
        lambda m: lines.append(str(m)), level="WARNING", format="{message} {extra}"
    )
    yield lines
    logger.remove(sink)


@pytest.mark.parametrize(("config", "says"), list(REFUSED.values()), ids=list(REFUSED))
async def test_the_api_refuses_what_cannot_run(
    monkeypatch, config: dict[str, Any], says: str
) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        r = await app.api.post("/v1/agents", json={"name": "flux", "config": config})

    assert r.status_code == 422, r.text
    assert says in r.text


async def test_a_call_init_inline_agent_breaking_the_rule_is_refused(
    monkeypatch, redis_env, warnings
) -> None:
    """Before the caller is answered, no call row, in the API's words."""
    config, says = SMART_TURN_OFF
    async with (
        CallInitServer({"agent": config}) as server,
        run_app(
            Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        number = await _route(app, "twilio", server.url)
        await _ring_refused(app, "twilio", number)
        calls = await _calls(app)

    assert calls == []
    [refused] = [w for w in warnings if "agent_refused origin=call_init" in w]
    assert says in refused, refused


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

    assert read["config"]["stt"]["flux_turns"] == "smart_turn"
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
