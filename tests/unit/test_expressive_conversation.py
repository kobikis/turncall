"""The `expressive_conversation` agent setting (#582): where it travels and
what builds a call with it.

Its warnings are in `test_agent_config_warnings.py`.
"""

import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

import turncall
from turncall.api.v1.schemas.agents import AgentConfigSchema
from turncall.domain.models import AgentConfig
from turncall.orchestrator.call_session import pipeline_params
from turncall.services.agent_acceptance import AcceptedAgent, accept_raw_config
from turncall.services.agent_policies import AgentOrigin

pytestmark = pytest.mark.unit


class TestTheField:
    def test_it_is_off_by_default_everywhere(self) -> None:
        assert AgentConfig().expressive_conversation is False
        assert AgentConfigSchema().expressive_conversation is False

    def test_a_stored_agent_without_it_reads_as_off(self) -> None:
        """A config_blob written before #582 has no such key: no migration."""
        assert (
            AgentConfig.model_validate({"system_prompt": "hi"}).expressive_conversation
            is False
        )

    def test_it_survives_the_store_and_a_publish(self) -> None:
        """A save and a published version are both the schema's dump in
        `config_blob`, read back as the domain model on a call."""
        blob = AgentConfigSchema(expressive_conversation=True).model_dump()

        assert blob["expressive_conversation"] is True
        assert AgentConfig.model_validate(blob).expressive_conversation is True

    @pytest.mark.parametrize(
        "origin",
        [AgentOrigin.CALL_INIT, AgentOrigin.EVAL_INLINE, AgentOrigin.DEMO],
    )
    def test_an_inline_agent_carries_it(self, origin: AgentOrigin) -> None:
        accepted = accept_raw_config(
            {"system_prompt": "hi", "expressive_conversation": True}, origin=origin
        )

        assert isinstance(accepted, AcceptedAgent)
        assert accepted.config.expressive_conversation is True

    def test_a_demo_file_agent_carries_it(self, tmp_path: Path) -> None:
        from turncall.demo.agents import load_demo_agents

        path = tmp_path / "agents.json"
        path.write_text(
            json.dumps({"a": {"system_prompt": "hi", "expressive_conversation": True}})
        )

        agents = load_demo_agents(path, max_call_seconds=120)

        assert agents["a"].config.expressive_conversation is True


class TestThePipelineParams:
    def test_a_cascade_agent_with_it_on_builds_an_expressive_conversation(self) -> None:
        config = AgentConfig(expressive_conversation=True)

        params = pipeline_params(config.pipeline_mode, config.expressive_conversation)

        assert params.enable_expressive_conversation is True

    def test_a_cascade_agent_with_it_off_does_not(self) -> None:
        config = AgentConfig()

        params = pipeline_params(config.pipeline_mode, config.expressive_conversation)

        assert params.enable_expressive_conversation is False

    @pytest.mark.parametrize("on", [True, False])
    def test_an_s2s_agent_never_does(self, on: bool) -> None:
        config = AgentConfig(pipeline_mode="s2s", expressive_conversation=on)

        params = pipeline_params(config.pipeline_mode, config.expressive_conversation)

        assert params.enable_expressive_conversation is False

    def test_the_metrics_a_call_has_always_had_stay_on(self) -> None:
        params = pipeline_params("cascade", True)

        assert params.enable_metrics is True
        assert params.enable_usage_metrics is True

    def test_the_built_session_passes_the_agents_setting(self) -> None:
        """`build_call_session` hands the setting to the session it builds."""
        import inspect

        from turncall.orchestrator import pipeline_builder

        source = inspect.getsource(pipeline_builder)
        assert "expressive_conversation=config.expressive_conversation" in source


# The text channels: SMS, the Chat API and WhatsApp text. They run the agent's
# LLM with no TTS, so nothing there may act on the setting.
TEXT_PATHS = [
    "services/sms_chat.py",
    "services/text_agent.py",
    "services/whatsapp_chat.py",
    "services/llm_text.py",
    "services/chat_tools.py",
    "services/text_skills.py",
]


@pytest.mark.parametrize("relative", TEXT_PATHS)
def test_the_text_paths_never_read_it(relative: str) -> None:
    path = Path(turncall.__file__).parent / relative
    assert "expressive_conversation" not in path.read_text()


def test_saving_with_no_capable_voice_is_2xx_with_the_warnings(app) -> None:
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from turncall.api.deps import get_session
    from turncall.auth.context import AuthContext
    from turncall.auth.dependencies import resolve_auth_context
    from turncall.domain.enums import ProjectRole

    pid = uuid.uuid4()
    ctx = AuthContext(project_id=pid, api_key_id=uuid.uuid4(), role=ProjectRole.ADMIN)
    app.app.dependency_overrides[resolve_auth_context] = lambda: ctx
    app.app.dependency_overrides[get_session] = lambda: AsyncMock()

    def _row(*_: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id=uuid.uuid4(),
            project_id=pid,
            name="a",
            environment="production",
            version=1,
            state="draft",
            config_blob=kwargs["config_blob"],
            created_at=datetime.now(UTC),
            published_at=None,
        )

    repo = "turncall.storage.repositories.agent_repo"
    with (
        patch(f"{repo}.create_agent", AsyncMock(side_effect=_row)),
        patch(f"{repo}.get_next_version", AsyncMock(return_value=1)),
    ):
        r = app.post(
            "/v1/agents",
            headers={"Authorization": "Bearer x"},
            json={
                "name": "a",
                "config": {
                    "expressive_conversation": True,
                    "tts": {"provider": "deepgram"},
                },
            },
        )

    assert r.status_code in (200, 201), r.text
    data = r.json()["data"]
    assert data["config"]["expressive_conversation"] is True
    assert [w["code"] for w in data["warnings"]] == ["voice_cannot_express"]
