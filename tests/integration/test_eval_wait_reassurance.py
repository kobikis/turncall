"""An eval asserts that the agent chose silence while the caller waited (#505).

Wait reassurance asks the model, after each interval of quiet while an async
tool runs, whether to reassure the caller; answering with the silent mark
says nothing, and pipecat reports it as an `llm_marker` of kind `silent`. A
scripted scenario asserts that with the expectation it already has. Only the
providers are stubbed (the harness's stub LLM, which really calls tools); the
database, the worker's runner, the eval loopback, pipecat's harness and the
slow tool's webhook (run `live`) are real.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from aiohttp import web

from tests.harness.stubs import Given, Script, ToolCall, install_stub_providers
from tests.integration.test_eval_procedures import factory  # noqa: F401 - a fixture
from turncall.adapters.http_client import close_http_client
from turncall.config.settings import Settings
from turncall.domain.enums import EvalRunStatus
from turncall.evals.runner import execute_run
from turncall.orchestrator import pipeline_builder
from turncall.services.credentials import Credentials
from turncall.storage.models import ProjectRow
from turncall.storage.repositories import eval_repo

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

WAITING = "The user is waiting on background work"
SILENT_MARK = "∅"


class SlowTool:
    """The tool's webhook, answering after a few reassurance intervals."""

    def __init__(self) -> None:
        self.url = ""
        self._runner: web.AppRunner | None = None

    async def __aenter__(self) -> SlowTool:
        app = web.Application()
        app.router.add_post("/order_status", self._answer)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://127.0.0.1:{port}/order_status"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _answer(self, _request: web.Request) -> web.Response:
        await asyncio.sleep(3.0)
        return web.json_response({"status": "shipped"})


def _model(*, reassures: bool):
    """Calls the async tool for the caller, then answers every wait with the
    silent mark (or, `reassures`, with a line), and the result with words.
    The harness's opening is answered aloud: a silent mark there would pass
    the expectation with no wait at all."""

    def answer(given: Given) -> Any:
        last = given[-1]
        content = str(last.get("content"))
        if last["role"] == "developer" and content.startswith(WAITING):
            return "Still checking on that." if reassures else SILENT_MARK
        if "shipped" in content:
            return "It has shipped."
        if last == {"role": "user", "content": "Where is my order?"}:
            return ("Let me check.", ToolCall("order_status", {}))
        return "Hello."

    return answer


SCENARIO = {
    "turns": [
        {
            "user": "Where is my order?",
            "expect": [
                {"event": "llm_marker", "marker": "silent", "within_ms": 6000},
            ],
        }
    ]
}


async def _run(factory, monkeypatch, *, reassures: bool) -> Any:  # noqa: F811
    install_stub_providers(
        Script(agent=(_model(reassures=reassures),) * 20), monkeypatch.setattr
    )
    monkeypatch.setattr(
        pipeline_builder, "load_call_credentials", AsyncMock(return_value=Credentials())
    )
    async with SlowTool() as tool:
        async with factory() as session:
            project = ProjectRow(name=f"eval-wait-{uuid4().hex[:8]}")
            session.add(project)
            await session.flush()
            inline = {
                "system_prompt": "You are the orders agent.",
                "first_message": None,
                "wait_reassurance": {"enabled": True, "interval_secs": 1},
                "tools": [
                    {
                        "name": "order_status",
                        "description": "Look up the caller's order",
                        "parameters_schema": {"type": "object", "properties": {}},
                        "execution_mode": "async",
                        "webhook_url": tool.url,
                    }
                ],
            }
            run = await eval_repo.create_run(
                session,
                project_id=project.id,
                scenario_id=None,
                scenario_name="stays-quiet-while-waiting",
                kind="script",
                target={"type": "inline", "agent": inline},
                resolved_scenario={"definition": SCENARIO, "tool_policy": "live"},
                modality="text",
                iterations=1,
            )
            await session.commit()
            run_id = run.id

        try:
            await execute_run(run_id, session_factory=factory, settings=Settings())
        finally:
            # The live tool's webhook went through the process's pooled
            # client; no app lifespan here closes it before this loop ends.
            await close_http_client()

    async with factory() as session:
        return await eval_repo.get_run(session, run_id)


async def test_an_agent_that_chose_silence_passes(factory, monkeypatch):  # noqa: F811
    run = await _run(factory, monkeypatch, reassures=False)

    assert run.status == EvalRunStatus.PASSED.value, (run.error, run.results)


async def test_an_agent_that_spoke_instead_fails(factory, monkeypatch):  # noqa: F811
    run = await _run(factory, monkeypatch, reassures=True)

    assert run.status == EvalRunStatus.FAILED.value, (run.error, run.results)
