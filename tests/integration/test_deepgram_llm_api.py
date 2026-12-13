"""The agent API and read for `llm.provider: "deepgram"` (#571)."""

from __future__ import annotations

import pytest

from tests.harness import Script, run_app

pytestmark = pytest.mark.integration


async def test_base_url_is_a_422(monkeypatch) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        refused = await app.api.post(
            "/v1/agents",
            json={
                "name": "dg",
                "config": {
                    "llm": {"provider": "deepgram", "base_url": "https://gw.test/v1"}
                },
            },
        )

    assert refused.status_code == 422, refused.text
    assert "base_url is not supported for the deepgram provider" in refused.text


async def test_the_read_warns_on_think_fast_and_never_stores_it(monkeypatch) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        created = await app.api.post(
            "/v1/agents",
            json={
                "name": "dg",
                "config": {
                    "system_prompt": "You are Maya.",
                    "llm": {"provider": "deepgram"},
                },
            },
        )
        assert created.status_code == 201, created.text
        agent_id = created.json()["data"]["id"]
        read = (await app.api.get(f"/v1/agents/{agent_id}")).json()["data"]
        moved = await app.api.put(
            f"/v1/agents/{agent_id}",
            json={
                "config": {
                    "system_prompt": "You are Maya.",
                    "llm": {"provider": "deepgram", "model": "think-medium"},
                }
            },
        )
        after = (await app.api.get(f"/v1/agents/{agent_id}")).json()["data"]

    [warning] = [
        w for w in read["warnings"] if w["code"] == "model_improvement_program"
    ]
    assert warning["field"] == "llm.model"
    assert "Model Improvement Program" in warning["message"]
    assert moved.status_code == 200, moved.text
    assert [
        w for w in after["warnings"] if w["code"] == "model_improvement_program"
    ] == []


async def test_providers_lists_the_deepgram_llm(monkeypatch) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        listed = (await app.api.get("/v1/providers")).json()["data"]

    assert "deepgram" in listed["roles"]["llm"]
