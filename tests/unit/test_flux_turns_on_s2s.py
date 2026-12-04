"""`flux_turns` on an S2S agent (#503, #521 review): no STT stage reads it, and
neither the API nor acceptance checks it there, so the agent read warns and
the build logs, on one rule (`config_warnings.flux_turns_on_s2s_warning`)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from loguru import logger

from tests.conftest import creds
from turncall.domain.models import AgentConfig
from turncall.orchestrator.config_warnings import config_warnings
from turncall.orchestrator.pipeline_factory import create_pipeline

pytestmark = pytest.mark.unit

_FLUX = {"provider": "deepgram", "model": "flux-general-en", "flux_turns": "smart_turn"}


def _agent(mode: str, stt: dict) -> AgentConfig:
    return AgentConfig.model_validate(
        {"pipeline_mode": mode, "s2s": {"provider": "openai"}, "stt": stt}
    )


def test_the_agent_read_names_every_entry_that_sets_it() -> None:
    config = _agent("s2s", {**_FLUX, "failover": [{"provider": "deepgram"}, _FLUX]})

    [warning] = config_warnings(config)

    assert warning["code"] == "flux_turns_ignored_on_s2s"
    assert warning["fields"] == ["stt.flux_turns", "stt.failover[1].flux_turns"]
    assert warning["provider"] == "openai"


def test_the_default_and_cascade_say_nothing() -> None:
    assert config_warnings(_agent("s2s", {"provider": "deepgram"})) == []
    assert config_warnings(_agent("cascade", _FLUX)) == []


def test_the_build_logs_flux_turns_skipped() -> None:
    said: list[str] = []
    sink = logger.add(lambda m: said.append(str(m)), level="WARNING")
    try:
        create_pipeline(
            config=_agent("s2s", _FLUX),
            transport=MagicMock(),
            call_context=MagicMock(is_eval=True),
            pipecat_settings=SimpleNamespace(),
            credentials=creds("sk-test"),
        )
    finally:
        logger.remove(sink)

    assert any(
        "flux_turns_skipped" in line and "stt.flux_turns" in line for line in said
    )
