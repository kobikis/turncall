"""Deepgram transcribes the agent's audio for the judge (#502).

An audio run whose `judge.transcription` names `provider: deepgram`: the
caller's turn is synthesized (Kokoro, downloaded on first use), the agent
answers out loud, and the reply the judge reads came back from Deepgram's
pre-recorded API rather than a local Moonshine. Needs DEEPGRAM_API_KEY (the
transcriber, and the agent's STT and TTS) and GOOGLE_API_KEY (the agent's
LLM); skipped without either.
"""

from uuid import uuid4

import pytest
from tests.accepted import accepted

from turncall.domain.enums import EvalKind, EvalModality
from turncall.evals import scenario as scenario_mod
from turncall.evals.harness import run_iteration
from turncall.evals.runner import ResolvedTarget, map_script_result
from turncall.evals.snapshots import harness_config

pytestmark = [pytest.mark.live, pytest.mark.asyncio]


@pytest.fixture
def session_factory():
    """Only `build_call_pipeline`'s KB lookup uses this; an eval writes nothing."""
    from turncall.config.settings import Settings
    from turncall.storage.database import create_engine, create_session_factory

    return create_session_factory(create_engine(Settings().database))


async def test_a_reply_transcribed_by_deepgram_reaches_a_verdict(
    deepgram_key: str, google_key: str, session_factory
) -> None:
    from turncall.config.settings import Settings

    blob = {
        "system_prompt": "You are a terse geography assistant.",
        "first_message": None,
        "llm": {"provider": "google"},
        "stt": {"provider": "deepgram"},
        "tts": {"provider": "deepgram"},
    }
    target = ResolvedTarget(
        project_id=uuid4(), agent=accepted(blob), config_blob=blob, agent_id=None
    )
    definition = {
        "judge": {"transcription": {"provider": "deepgram"}},
        "turns": [
            {
                "user": "What is the capital of France? Answer with just the city.",
                "expect": [
                    {"event": "response", "text_contains": "Paris", "within_ms": 30000}
                ],
            }
        ],
    }
    merged = scenario_mod.with_modality(definition, EvalModality.AUDIO)
    parsed = scenario_mod.parse(merged, name="live-deepgram-transcription")
    assert harness_config(parsed)["bot_transcription_provider"] == "deepgram"

    result = await run_iteration(
        parsed=parsed,
        kind=EvalKind.SCRIPTED,
        target=target,
        modality=EvalModality.AUDIO,
        settings=Settings(),
        session_factory=session_factory,
        run_id=uuid4(),
        tool_mocks=None,
    )

    assert result.passed, [str(f) for f in result.failures]
    assert "response" in {e.get("type") for e in result.events_seen}
    outcome = map_script_result(result, iteration=1, parsed=parsed)
    reply = next(m for m in outcome.entry["transcript"] if m["role"] == "assistant")
    assert "paris" in reply["content"].lower()
