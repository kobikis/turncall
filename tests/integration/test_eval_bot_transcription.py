"""The judge's transcriber over the real runner (#502).

A stored scenario whose judge hears the agent (`judge.modality: audio`) is run
twice: once with nothing configured, so Moonshine is the transcriber, then with
`EVAL_BOT_TRANSCRIPTION_PROVIDER=deepgram`. Each run's `harness_config` names
its transcriber, and the second carries `judge_changed`, since a red run after
a transcriber swap is attributable to it. Only the agent's providers are
stubbed; the database, the runner, the eval loopback and pipecat's harness are
the real ones. Nothing asserts on `response`, so no transcriber is built and
no key or model is needed — the live test transcribes for real.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.harness.stubs import Script, install_stub_providers
from turncall.config.settings import Settings
from turncall.domain.enums import EvalRunStatus
from turncall.evals.runner import execute_run
from turncall.orchestrator import pipeline_builder
from turncall.services.credentials import Credentials
from turncall.storage.database import create_engine, create_session_factory
from turncall.storage.models import ProjectRow
from turncall.storage.repositories import eval_repo

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

# The judge block asks for audio, so the run resolves a transcriber; the
# assertion is on the model's text, so none is built.
DEFINITION = {
    "judge": {"modality": "audio"},
    "turns": [
        {
            "user": "hello",
            "expect": [
                {"event": "llm_response", "text_contains": "Hello", "within_ms": 30000}
            ],
        }
    ],
}
AGENT = {"system_prompt": "Greet the caller.", "first_message": None}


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


async def _scenario(factory) -> tuple[Any, Any]:
    async with factory() as session:
        project = ProjectRow(name=f"eval-transcription-{uuid4().hex[:8]}")
        session.add(project)
        await session.flush()
        scenario = await eval_repo.create_scenario(
            session,
            project_id=project.id,
            name="greets",
            kind="script",
            definition=DEFINITION,
            schema_version="pipecat-1.13",
        )
        await session.commit()
        return project.id, scenario.id


async def _run(factory, project_id, scenario_id, settings: Settings) -> Any:
    async with factory() as session:
        run = await eval_repo.create_run(
            session,
            project_id=project_id,
            scenario_id=scenario_id,
            scenario_name="greets",
            kind="script",
            target={"type": "inline", "agent": AGENT},
            resolved_scenario={"definition": DEFINITION},
            modality="text",
            iterations=1,
        )
        await session.commit()
        run_id = run.id

    await execute_run(run_id, session_factory=factory, settings=settings)

    async with factory() as session:
        return await eval_repo.get_run(session, run_id)


async def test_a_transcriber_swap_is_recorded_and_announced(factory, monkeypatch):
    install_stub_providers(
        Script(agent=("Hello, how can I help?",) * 4), monkeypatch.setattr
    )
    monkeypatch.setattr(
        pipeline_builder, "load_call_credentials", AsyncMock(return_value=Credentials())
    )
    project_id, scenario_id = await _scenario(factory)

    first = await _run(factory, project_id, scenario_id, Settings())
    assert first.status == EvalRunStatus.PASSED.value, (first.error, first.results)
    assert first.harness_config["bot_transcription_provider"] == "moonshine"
    assert "judge_changed" not in {w["code"] for w in first.warnings}

    deepgram = Settings()
    deepgram.evals.bot_transcription_provider = "deepgram"
    second = await _run(factory, project_id, scenario_id, deepgram)

    assert second.status == EvalRunStatus.PASSED.value, (second.error, second.results)
    assert second.harness_config["bot_transcription_provider"] == "deepgram"
    [changed] = [w for w in second.warnings if w["code"] == "judge_changed"]
    assert changed["judge"]["bot_transcription_provider"] == {
        "previous": "moonshine",
        "current": "deepgram",
    }
