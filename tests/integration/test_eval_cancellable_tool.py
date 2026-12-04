"""A cancellable async tool in an eval run (#504), over the real runner,
harness and pipeline.

`cancel_<name>` is never mocked, beside `load_skill` and `move_to_step`: it
stops the agent's own call and reaches nothing outside the eval, so it runs
under `mock_only`, is recorded `applied`, and a scenario's mock for it is
ignored with a `mock_ignored` warning. A scenario can assert the cancel with
the `function_call` expectation it already has. Only the providers are
stubbed (the harness's stub LLM, which really calls tools).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.harness.stubs import Given, Script, ToolCall, install_stub_providers
from tests.integration.test_eval_procedures import factory  # noqa: F401 - a fixture
from turncall.config.settings import Settings
from turncall.domain.enums import EvalRunStatus
from turncall.evals.runner import execute_run
from turncall.orchestrator import pipeline_builder
from turncall.services.credentials import Credentials
from turncall.storage.models import ProjectRow
from turncall.storage.repositories import eval_repo

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

CHECK_STOCK = {
    "name": "check_stock",
    "description": "Check the stock of a product",
    "parameters_schema": {"type": "object", "properties": {}},
    "webhook_url": "https://crm.test/check_stock",
    "execution_mode": "async",
    "cancellable": True,
}

SCENARIO = {
    "turns": [
        {"user": "Check the stock for A1, please."},
        {
            "user": "Actually, never mind.",
            "expect": [
                {
                    "event": "function_call",
                    "calls": [{"name": "cancel_check_stock"}],
                    "within_ms": 10000,
                }
            ],
        },
    ]
}


def _agent(given: Given) -> Any:
    last = given[-1]
    text = str(last.get("content"))
    if last["role"] == "user" and "stock" in text:
        return ("Let me check.", ToolCall("check_stock", {}))
    if last["role"] == "user" and "never mind" in text:
        return ToolCall("cancel_check_stock", {})
    return "Okay."


async def _run(factory, monkeypatch, *, mocks: dict[str, Any]) -> Any:  # noqa: F811
    install_stub_providers(Script(agent=(_agent,) * 12), monkeypatch.setattr)
    monkeypatch.setattr(
        pipeline_builder, "load_call_credentials", AsyncMock(return_value=Credentials())
    )
    async with factory() as session:
        project = ProjectRow(name=f"eval-cancellable-{uuid4().hex[:8]}")
        session.add(project)
        await session.flush()
        inline = {
            "system_prompt": "You are the stock agent.",
            "first_message": None,
            "tools": [CHECK_STOCK],
        }
        run = await eval_repo.create_run(
            session,
            project_id=project.id,
            scenario_id=None,
            scenario_name="drops-the-lookup",
            kind="script",
            target={"type": "inline", "agent": inline},
            resolved_scenario={"definition": SCENARIO, "tool_mocks": mocks},
            modality="text",
            iterations=1,
        )
        await session.commit()
        run_id = run.id

    await execute_run(run_id, session_factory=factory, settings=Settings())

    async with factory() as session:
        return await eval_repo.get_run(session, run_id)


async def test_the_cancel_tool_runs_unmocked_and_its_mock_is_ignored(
    factory,  # noqa: F811 - the imported fixture
    monkeypatch,
):
    run = await _run(
        factory,
        monkeypatch,
        mocks={"check_stock": {"in_stock": 3}, "cancel_check_stock": {"ok": True}},
    )

    # Passed, not errored: under `mock_only` the cancel was not refused.
    assert run.status == EvalRunStatus.PASSED.value, (run.error, run.results)
    [entry] = run.results
    outcomes = {c["tool_name"]: c["outcome"] for c in entry["tool_calls"]}
    assert outcomes == {"check_stock": "mocked", "cancel_check_stock": "applied"}
    [cancel] = [
        c for c in entry["tool_calls"] if c["tool_name"] == "cancel_check_stock"
    ]
    # Pipecat's own answer, never the scenario's mock.
    assert '"ok"' not in cancel["result"]
    warnings = {w["code"]: w for w in run.warnings}
    assert warnings["mock_ignored"]["tools"] == ["cancel_check_stock"]
    assert "mock_matches_no_tool" not in warnings
