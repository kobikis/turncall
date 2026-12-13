"""Where `wait_reassurance` runs (#505), at the API and at call-init.

It runs on an `llm` the call builds: cascade's, and gpt-live-1's client
delegate. Every other S2S agent is refused — a 422 at agent create, and a
call-init inline agent refused at the carrier before the caller is answered
(agent acceptance, the same rule and words). Over the running app.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.harness import HARNESS_AGENT, run_app
from tests.integration.test_call_init_project_scope import (
    SCRIPT,
    _calls,
    _ring_refused,
    _route,
    _wrap_voice_llm,
    prompts,  # noqa: F401 - a fixture
)
from tests.integration.test_text_session_variables import CallInitServer
from tests.integration.test_voice_call_init_acceptance import (
    warnings,  # noqa: F401 - a fixture
)
from turncall.orchestrator.wait_reassurance import S2S_REFUSAL

pytestmark = pytest.mark.integration

ON = {"enabled": True, "interval_secs": 4}
END_CALL = {"name": "end_call", "description": "End", "parameters_schema": {}}
REALTIME = {
    **HARNESS_AGENT,
    "pipeline_mode": "s2s",
    "s2s": {"provider": "openai"},
    "wait_reassurance": ON,
}


async def _create(app: Any, config: dict[str, Any]) -> Any:
    return await app.api.post("/v1/agents", json={"name": "w", "config": config})


async def test_the_api_stores_it_off_by_default_and_on_when_asked(monkeypatch):
    async with run_app(
        SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        default = await _create(app, HARNESS_AGENT)
        on = await _create(app, {**HARNESS_AGENT, "wait_reassurance": ON})

    assert default.status_code == 201, default.text
    stored = default.json()["data"]["config"]["wait_reassurance"]
    assert stored == {"enabled": False, "interval_secs": 10.0}
    assert on.status_code == 201, on.text
    assert on.json()["data"]["config"]["wait_reassurance"] == {
        "enabled": True,
        "interval_secs": 4.0,
    }


@pytest.mark.parametrize(
    "config",
    [
        REALTIME,
        {**REALTIME, "s2s": {"provider": "google"}},
        # gpt-live-1 with no tools has no delegate to reassure from.
        {**REALTIME, "s2s": {"provider": "openai_live"}},
        # Responses mode: the live service runs the tools, no delegate LLM.
        {
            **REALTIME,
            "s2s": {
                "provider": "openai_live",
                "delegation": {"mode": "responses", "model": "gpt-5.4-mini"},
            },
            "tools": [END_CALL],
        },
    ],
)
async def test_the_api_refuses_it_on_s2s_without_a_client_delegate(
    monkeypatch, config: dict[str, Any]
):
    async with run_app(
        SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        response = await _create(app, config)

    assert response.status_code == 422, response.text
    assert S2S_REFUSAL in response.text


async def test_the_api_takes_it_on_a_gpt_live_1_client_delegate(monkeypatch):
    config = {**REALTIME, "s2s": {"provider": "openai_live"}, "tools": [END_CALL]}
    async with run_app(
        SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        response = await _create(app, config)

    assert response.status_code == 201, response.text


@pytest.mark.parametrize("interval", [0, 0.5, 301])
async def test_the_api_refuses_an_interval_out_of_range(monkeypatch, interval: float):
    config = {
        **HARNESS_AGENT,
        "wait_reassurance": {"enabled": True, "interval_secs": interval},
    }
    async with run_app(
        SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        response = await _create(app, config)

    assert response.status_code == 422, response.text
    assert "interval_secs" in response.text


async def test_call_init_refuses_an_inline_s2s_agent_with_it(
    monkeypatch,
    redis_env,
    prompts,  # noqa: F811 - the imported fixture
    warnings,  # noqa: F811 - the imported fixture
):
    async with (
        CallInitServer({"agent": REALTIME}) as server,
        run_app(
            SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        built = _wrap_voice_llm(monkeypatch, prompts)
        number = await _route(app, "twilio", server.url)
        await _ring_refused(app, "twilio", number)
        calls = await _calls(app)

    assert len(server.requests) == 1
    assert calls == []
    assert built == []
    [refused] = [line for line in warnings if "agent_refused" in line]
    assert "origin=call_init" in refused
    assert "field=wait_reassurance" in refused
    assert S2S_REFUSAL in refused
