"""Honest eval verdicts (#501), over the real runner, harness and pipeline.

A judge whose call fails twice decided nothing: pipecat 1.17 reports it as a
`judge_no_verdict` failure, and the run is `errored`, never `failed`, its entry
carrying the judge's error with the credential the provider echoed masked. A
`metrics` expectation asserts something, so a scenario resting on one is not
warned `scenario_cannot_fail`, and passes when the agent's metrics arrive.

Only the providers are stubbed — the harness's stub agent LLM, and a judge
whose every question fails the way an out-of-credits provider's does; the
database, the worker's runner, the eval loopback and pipecat's harness and
judge are the real ones.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.harness.stubs import Script, install_stub_providers
from turncall.config.settings import Settings
from turncall.domain.enums import EvalRunStatus
from turncall.evals import judges
from turncall.evals.runner import execute_run
from turncall.orchestrator import pipeline_builder
from turncall.services.credentials import Credentials
from turncall.storage.database import create_engine, create_session_factory
from turncall.storage.models import ProjectRow
from turncall.storage.repositories import eval_repo

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

KEY = "sk-proj-AbCdEf0123456789abcdefXYZ"
REFUSAL = (
    f"Error code: 401 - {{'error': {{'message': 'Incorrect API key provided: {KEY}'}}}}"
)

JUDGED = {
    "turns": [
        {
            "user": "What are your hours?",
            "expect": [
                {
                    "event": "llm_response",
                    "eval": "states the opening hours",
                    "allow_continue": False,
                    "within_ms": 15000,
                }
            ],
        }
    ]
}

MEASURED = {
    "turns": [
        {
            "user": "What are your hours?",
            "expect": [
                {
                    "event": "metrics",
                    "metric": "ttfb",
                    "check_from": "turn_start",
                    "within_ms": 15000,
                }
            ],
        }
    ]
}


@pytest.fixture
async def factory():
    engine = create_engine(Settings().database)
    session_factory = create_session_factory(engine)
    try:
        async with session_factory() as session:
            await session.connection()
    except Exception:
        pytest.skip("Postgres not reachable")
    yield session_factory
    await engine.dispose()


@pytest.fixture
def failing_judge(monkeypatch) -> list[int]:
    """The `ollama` judge, every question refused with the key echoed back.

    Returns how many times it was asked: pipecat asks twice before it gives up.
    """
    from pipecat.classifiers.base_classifier import ClassifierError
    from pipecat.classifiers.llm.classifier import LLMClassifier

    asked: list[int] = []

    class OutOfCredits(LLMClassifier):
        async def _ask(self, state, questions, inputs=()):
            asked.append(1)
            raise ClassifierError(f"{self._llm} failed to answer: {REFUSAL}")

    def build(config: dict[str, Any]) -> Any:
        return OutOfCredits(llm=judges.ollama(config))

    monkeypatch.setattr(judges, "ollama_judge", build)
    return asked


async def _run(factory, monkeypatch, definition: dict[str, Any]) -> Any:
    install_stub_providers(
        Script(agent=("We are open from nine to five.",) * 4), monkeypatch.setattr
    )
    monkeypatch.setattr(
        pipeline_builder, "load_call_credentials", AsyncMock(return_value=Credentials())
    )
    async with factory() as session:
        project = ProjectRow(name=f"eval-verdicts-{uuid4().hex[:8]}")
        session.add(project)
        await session.flush()
        run = await eval_repo.create_run(
            session,
            project_id=project.id,
            scenario_id=None,
            scenario_name="states-the-hours",
            kind="script",
            target={
                "type": "inline",
                "agent": {"system_prompt": "You are the front desk."},
            },
            resolved_scenario={
                "definition": definition,
                "judge": {"provider": "ollama"},
            },
            modality="text",
            iterations=1,
        )
        await session.commit()
        run_id = run.id

    await execute_run(run_id, session_factory=factory, settings=Settings())

    async with factory() as session:
        return await eval_repo.get_run(session, run_id)


async def test_a_judge_with_no_verdict_errors_the_run(
    factory, monkeypatch, failing_judge
):
    run = await _run(factory, monkeypatch, JUDGED)

    # Errored, not failed: nothing was decided about the agent.
    assert run.status == EvalRunStatus.ERRORED.value, (run.error, run.results)
    assert (run.passed_count, run.failed_count) == (0, 0)
    assert len(failing_judge) >= 2, "pipecat asks twice before giving up"

    [entry] = run.results
    assert entry["passed"] is None
    assert entry["error"].startswith("the judge gave no verdict: turn 0: ")
    assert "Incorrect API key provided" in entry["error"]
    assert run.error == entry["error"]
    [stored] = entry["failures"]
    assert stored["kind"] == "judge_no_verdict"
    # The conversation ran; it is kept for whoever reads why.
    assert "nine to five" in str(entry["transcript"])
    # The key the provider echoed is nowhere the run is stored or announced.
    assert KEY not in str(run.results)
    assert KEY not in (run.error or "")


async def test_a_metrics_expectation_asserts_and_passes(factory, monkeypatch):
    run = await _run(factory, monkeypatch, MEASURED)

    assert run.status == EvalRunStatus.PASSED.value, (run.error, run.results)
    codes = [w["code"] for w in run.warnings or []]
    assert "scenario_cannot_fail" not in codes
    assert "content_free_expectations" not in codes
