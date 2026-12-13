"""Deepgram-hosted LLMs: `llm.provider: "deepgram"` (#571).

Voice on pipecat's `DeepgramLLMService`, text on TurnCall's OpenAI-style
dialect against `/v1/think`, both on the `deepgram` account. The training
opt-out is one rule, `deepgram_llm_config.mip_opt_out`, used by both routes.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import ValidationError

from tests.accepted import accepted
from tests.conftest import creds
from turncall.api.v1.schemas.agents import AgentConfigSchema
from turncall.domain.models import AgentConfig, LLMConfig
from turncall.orchestrator.config_warnings import config_warnings
from turncall.orchestrator.pipeline_factory import _create_llm_service
from turncall.services.credentials import Credentials
from turncall.services.llm_text import (
    _resolve_api_key,
    _resolve_base_url,
    complete_text,
)

HOUSE_MODEL = "think-fast"
OTHER_MODEL = "think-medium"
TOOL = {
    "name": "lookup",
    "description": "Look up an order",
    "parameters": {"type": "object", "properties": {}},
}


def _voice(llm: dict, **keys: str):
    config = AgentConfig.model_validate({"llm": {"provider": "deepgram", **llm}})
    return _create_llm_service(config, creds("sk-openai", **keys))


def _sent_body(service) -> dict:
    params = service.build_chat_completion_params(
        {"messages": [], "tools": [], "tool_choice": None}
    )
    return params.get("extra_body", {})


@pytest.mark.unit
class TestTheVoiceService:
    def test_built_as_pipecats_deepgram_llm(self) -> None:
        from pipecat.services.deepgram.llm import DeepgramLLMService

        assert isinstance(_voice({}, deepgram="k"), DeepgramLLMService)

    def test_an_unnamed_model_is_think_fast(self) -> None:
        assert _voice({}, deepgram="k")._settings.model == HOUSE_MODEL

    def test_a_named_model_is_sent_as_named(self) -> None:
        assert _voice({"model": OTHER_MODEL}, deepgram="k")._settings.model == (
            OTHER_MODEL
        )

    def test_it_talks_to_deepgram_with_token_auth(self) -> None:
        service = _voice({}, deepgram="dg-platform")

        assert str(service._client.base_url).startswith("https://api.deepgram.com/v1")
        assert service._client.default_headers["Authorization"] == "Token dg-platform"

    def test_the_agents_key_then_the_projects_then_the_platforms(self) -> None:
        config = AgentConfig.model_validate({"llm": {"provider": "deepgram"}})
        both = Credentials(
            platform={"deepgram": "platform"},
            project={"deepgram": {"api_key": "project"}},
        )
        assert _create_llm_service(config, both)._client.api_key == "project"
        inline = AgentConfig.model_validate(
            {"llm": {"provider": "deepgram", "api_key": "agent"}}
        )
        assert _create_llm_service(inline, both)._client.api_key == "agent"

    def test_max_tokens_is_not_a_setting(self) -> None:
        """So pipecat has nothing to warn about on every turn."""
        service = _voice({"max_tokens": 256}, deepgram="k")

        service.build_chat_completion_params(
            {"messages": [], "tools": [], "tool_choice": None}
        )
        assert service._warned_unsupported == set()

    def test_reasoning_effort_unset_sends_nothing_and_set_rides_the_setting(
        self,
    ) -> None:
        unset = _voice({}, deepgram="k").build_chat_completion_params(
            {"messages": [], "tools": [], "tool_choice": None}
        )
        assert "reasoning_effort" not in unset
        set_ = _voice({"reasoning_effort": "low"}, deepgram="k")
        assert set_._settings.reasoning_effort == "low"


@pytest.mark.unit
class TestTheTrainingOptOut:
    def test_sent_on_every_model_but_think_fast(self) -> None:
        assert _sent_body(_voice({"model": OTHER_MODEL}, deepgram="k")) == {
            "mip_opt_out": True
        }

    def test_nothing_is_sent_for_think_fast(self) -> None:
        assert _sent_body(_voice({}, deepgram="k")) == {}
        assert _sent_body(_voice({"model": HOUSE_MODEL}, deepgram="k")) == {}

    def test_a_failover_member_carries_it_by_its_own_model(self) -> None:
        config = AgentConfig.model_validate(
            {
                "llm": {
                    "provider": "openai",
                    "failover": [
                        {"provider": "deepgram", "model": OTHER_MODEL},
                        {"provider": "deepgram"},
                    ],
                }
            }
        )

        def member(i: int):
            return _create_llm_service(
                config.model_copy(update={"llm": config.llm.failover[i]}),
                creds("k", deepgram="k"),
            )

        assert _sent_body(member(0)) == {"mip_opt_out": True}
        assert _sent_body(member(1)) == {}

    @pytest.mark.asyncio
    async def test_warm_up_opts_out_too_and_asks_for_no_token_cap(self) -> None:
        from turncall.orchestrator.llm_warm_up import warm_up

        service = _voice({"model": OTHER_MODEL}, deepgram="k")
        stream = MagicMock()
        stream.close = AsyncMock()
        create = AsyncMock(return_value=stream)
        service._client = MagicMock()
        service._client.chat.completions.create = create

        await warm_up(service)

        sent = create.await_args.kwargs
        assert sent["extra_body"] == {"mip_opt_out": True}
        assert "max_completion_tokens" not in sent
        assert "max_tokens" not in sent
        stream.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_warm_up_on_think_fast_sends_no_opt_out(self) -> None:
        from turncall.orchestrator.llm_warm_up import warm_up

        service = _voice({}, deepgram="k")
        service._client = MagicMock()
        service._client.chat.completions.create = AsyncMock(
            return_value=MagicMock(close=AsyncMock())
        )

        await warm_up(service)

        assert (
            "extra_body"
            not in service._client.chat.completions.create.await_args.kwargs
        )


@pytest.mark.unit
class TestMissingKeys:
    def test_deepgram_is_named_once_for_stt_tts_and_llm(self) -> None:
        config = AgentConfig.model_validate(
            {
                "llm": {
                    "provider": "deepgram",
                    "failover": [{"provider": "deepgram", "model": OTHER_MODEL}],
                }
            }
        )
        assert Credentials(platform={}).missing_keys(config) == ["deepgram"]

    def test_the_account_is_deepgram_not_a_new_provider(self) -> None:
        from turncall.domain.providers import account_for, accounts

        assert account_for("deepgram") == "deepgram"
        assert accounts()["deepgram"]["llm"] == ["deepgram"]


@pytest.mark.unit
class TestRefusals:
    def test_base_url_is_a_422_at_the_api(self) -> None:
        with pytest.raises(ValidationError, match="base_url is not supported"):
            AgentConfigSchema.model_validate(
                {"llm": {"provider": "deepgram", "base_url": "https://gw.test"}}
            )

    def test_agent_acceptance_refuses_an_inline_agent(self) -> None:
        with pytest.raises(AssertionError, match="base_url is not supported"):
            accepted(
                {"llm": {"provider": "deepgram", "base_url": "https://gw.test/v1"}}
            )

    def test_agent_acceptance_refuses_an_inline_failover_member(self) -> None:
        with pytest.raises(AssertionError, match=r"llm\.failover\[0\]"):
            accepted(
                {
                    "llm": {
                        "failover": [
                            {"provider": "deepgram", "base_url": "https://gw.test/v1"}
                        ]
                    }
                }
            )

    def test_reasoning_effort_is_refused_for_no_value_today(self) -> None:
        for effort in ("minimal", "low", "medium", "high"):
            accepted({"llm": {"provider": "deepgram", "reasoning_effort": effort}})

    def test_a_plain_deepgram_agent_is_accepted(self) -> None:
        accepted({"llm": {"provider": "deepgram"}})


@pytest.mark.unit
class TestTheReadWarning:
    def _warnings(self, llm: dict) -> list[dict]:
        config = AgentConfig.model_validate({"llm": llm})
        return [
            w
            for w in config_warnings(config)
            if w["code"] == "model_improvement_program"
        ]

    def test_an_unset_model_runs_think_fast_and_warns(self) -> None:
        [warning] = self._warnings({"provider": "deepgram"})
        assert warning["field"] == "llm.model"
        assert "Model Improvement Program" in warning["message"]

    def test_another_model_does_not(self) -> None:
        assert self._warnings({"provider": "deepgram", "model": OTHER_MODEL}) == []

    def test_each_failover_member_on_think_fast_is_named(self) -> None:
        warnings = self._warnings(
            {
                "provider": "openai",
                "failover": [
                    {"provider": "deepgram", "model": OTHER_MODEL},
                    {"provider": "deepgram", "model": HOUSE_MODEL},
                    {"provider": "deepgram"},
                ],
            }
        )
        assert [w["field"] for w in warnings] == [
            "llm.failover[1].model",
            "llm.failover[2].model",
        ]

    def test_another_provider_never_warns(self) -> None:
        assert self._warnings({"provider": "openai", "model": HOUSE_MODEL}) == []


@pytest.fixture
def fake_think():
    """A fake `/v1/think`: records each request, answers from a script."""
    sent: list[httpx.Request] = []
    replies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=replies.pop(0))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, sent, replies


def _reply(message: dict) -> dict:
    return {"choices": [{"message": message}], "usage": {"total_tokens": 7}}


@pytest.mark.unit
class TestTheTextRoute:
    def test_the_url_is_fixed_whatever_the_agent_says(self) -> None:
        config = LLMConfig(provider="deepgram", base_url="https://elsewhere.test")
        assert _resolve_base_url(config) == "https://api.deepgram.com/v1"

    def test_the_key_comes_from_the_deepgram_account(self) -> None:
        config = LLMConfig(provider="deepgram")
        keys = Credentials(
            platform={"deepgram": "env"}, project={"deepgram": {"api_key": "proj"}}
        )
        assert _resolve_api_key(config, keys) == "proj"

    @pytest.mark.asyncio
    async def test_posts_to_think_with_token_auth_no_developer_and_a_tool_loop(
        self, fake_think, monkeypatch
    ) -> None:
        client, sent, replies = fake_think
        monkeypatch.setattr(
            "turncall.services.llm_text.get_http_client", lambda: client
        )
        replies += [
            _reply(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                }
            ),
            _reply({"role": "assistant", "content": "It shipped."}),
        ]
        execute = AsyncMock(return_value="shipped")
        config = LLMConfig(provider="deepgram", model=OTHER_MODEL, max_tokens=99)

        result = await complete_text(
            config,
            [
                {"role": "system", "content": "You help."},
                {"role": "user", "content": "Where is it?"},
            ],
            tools=[TOOL],
            execute_tool=execute,
            credentials=Credentials(platform={"deepgram": "dg-key"}),
        )

        assert result.text == "It shipped."
        assert len(sent) == 2
        for request in sent:
            assert str(request.url) == "https://api.deepgram.com/v1/think"
            assert request.headers["authorization"] == "Token dg-key"
            body = json.loads(request.content)
            assert body["mip_opt_out"] is True
            assert "max_tokens" not in body
            assert "max_completion_tokens" not in body
            assert "developer" not in {m["role"] for m in body["messages"]}
        assert json.loads(sent[1].content)["messages"][-1]["role"] == "tool"

    @pytest.mark.asyncio
    async def test_think_fast_sends_no_opt_out(self, fake_think, monkeypatch) -> None:
        client, sent, replies = fake_think
        monkeypatch.setattr(
            "turncall.services.llm_text.get_http_client", lambda: client
        )
        replies.append(_reply({"role": "assistant", "content": "Hi"}))

        await complete_text(
            LLMConfig(provider="deepgram"),
            [{"role": "user", "content": "hello"}],
            credentials=Credentials(platform={"deepgram": "k"}),
        )

        body = json.loads(sent[0].content)
        assert body["model"] == HOUSE_MODEL
        assert "mip_opt_out" not in body

    @pytest.mark.asyncio
    async def test_a_named_think_fast_sends_no_opt_out_on_text(
        self, fake_think, monkeypatch
    ) -> None:
        client, sent, replies = fake_think
        monkeypatch.setattr(
            "turncall.services.llm_text.get_http_client", lambda: client
        )
        replies.append(_reply({"role": "assistant", "content": "Hi"}))

        await complete_text(
            LLMConfig(provider="deepgram", model=HOUSE_MODEL),
            [{"role": "user", "content": "hello"}],
            credentials=Credentials(platform={"deepgram": "k"}),
        )

        assert "mip_opt_out" not in json.loads(sent[0].content)

    def test_the_text_route_imports_no_pipecat(self) -> None:
        import ast
        import inspect

        from turncall.orchestrator import deepgram_llm_config
        from turncall.services import llm_text

        for module in (llm_text, deepgram_llm_config):
            imported = [
                node
                for node in ast.walk(ast.parse(inspect.getsource(module)))
                if isinstance(node, ast.ImportFrom | ast.Import)
            ]
            names = [
                getattr(n, "module", None) or a.name
                for n in imported
                for a in getattr(n, "names", [])
            ]
            assert not [n for n in names if n and n.startswith("pipecat")]
