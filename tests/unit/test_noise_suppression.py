"""Noise suppression: RNNoise on the caller's audio, on every voice transport,
never a reason for a call to fail (#573, #560).

The inbound mirror of ambience (`test_ambience_wiring.py`): each voice factory
is checked to carry the filter it is given; that every call is handed one is
`run_call`'s (`tests/integration/test_run_call.py`).
"""

import inspect
import json
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from tests.accepted import accepted
from turncall.api.v1.schemas.agents import AgentConfigSchema
from turncall.domain.enums import CallEventType, NoiseSuppressionUnavailableReason
from turncall.domain.models import AgentConfig
from turncall.evals.run_warnings import warn_noise_suppression_skipped
from turncall.evals.targets import ResolvedTarget
from turncall.orchestrator import noise_suppression as ns
from turncall.orchestrator import transport_factory as tf

pytestmark = pytest.mark.unit

VOICE_FACTORIES = {
    "create_carrier_transport": lambda f: tf.create_carrier_transport(
        "twilio", MagicMock(), tf.CarrierStream("MZ1"), noise_filter=f
    ),
    "create_webrtc_transport": lambda f: tf.create_webrtc_transport(noise_filter=f)[0],
    "create_whatsapp_transport": lambda f: tf.create_whatsapp_transport(
        MagicMock(), noise_filter=f
    ),
}


class TestConfig:
    def test_off_by_default(self) -> None:
        assert AgentConfigSchema().noise_suppression.enabled is False
        assert AgentConfig().noise_suppression.enabled is False

    def test_it_round_trips_through_the_stored_blob(self) -> None:
        blob = AgentConfigSchema(noise_suppression={"enabled": True}).model_dump()
        assert blob["noise_suppression"] == {"enabled": True}
        assert AgentConfig.model_validate(blob).noise_suppression.enabled is True

    @pytest.mark.parametrize(
        "block", [{"enabled": "maybe"}, {"enabled": True, "engine": "krisp"}, "on"]
    )
    def test_a_malformed_value_is_refused_at_the_api(self, block) -> None:
        with pytest.raises(ValidationError):
            AgentConfigSchema(noise_suppression=block)

    @pytest.mark.parametrize("block", [{"enabled": "maybe"}, "on", 7, {"enabled": [1]}])
    def test_an_inline_agents_bad_value_is_off_not_fatal(self, block) -> None:
        cfg = AgentConfig.model_validate(
            {"system_prompt": "hi", "noise_suppression": block}
        )
        assert cfg.noise_suppression.enabled is False
        assert cfg.system_prompt == "hi"


class TestTransports:
    @pytest.mark.parametrize("name", sorted(VOICE_FACTORIES))
    def test_every_voice_transport_carries_the_filter_it_is_given(self, name) -> None:
        marker = ns.ReportingRNNoiseFilter(MagicMock())
        assert VOICE_FACTORIES[name](marker)._params.audio_in_filter is marker

    @pytest.mark.parametrize("name", sorted(VOICE_FACTORIES))
    def test_no_filter_means_none(self, name) -> None:
        assert VOICE_FACTORIES[name](None)._params.audio_in_filter is None

    def test_every_voice_factory_is_covered(self) -> None:
        factories = {
            n
            for n, f in vars(tf).items()
            if n.startswith("create_") and n.endswith("_transport") and callable(f)
        }
        assert factories - {"create_eval_transport"} == set(VOICE_FACTORIES)

    def test_the_eval_transport_cannot_take_one(self) -> None:
        assert (
            "noise_filter" not in inspect.signature(tf.create_eval_transport).parameters
        )


def _ctx(records: bool = True) -> Any:
    return SimpleNamespace(
        call_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        records=records,
    )


def _recorded(store) -> list[tuple[str, dict]]:
    return [(c.args[1], c.args[2]) for c in store.await_args_list]


@pytest.mark.asyncio
class TestNeverAReasonToFail:
    def _on(self) -> AgentConfig:
        return AgentConfig.model_validate({"noise_suppression": {"enabled": True}})

    async def test_off_builds_nothing_and_records_nothing(self) -> None:
        with patch.object(ns, "store_call_event", AsyncMock()) as store:
            got = await ns.build_noise_filter(AgentConfig(), _ctx(), sample_rate=8000)
        assert got is None
        store.assert_not_awaited()

    @pytest.mark.parametrize("rate", [8000, 16000])
    async def test_on_builds_the_filter_at_a_voice_rate(self, rate) -> None:
        with patch.object(ns, "store_call_event", AsyncMock()) as store:
            got = await ns.build_noise_filter(self._on(), _ctx(), sample_rate=rate)
        assert isinstance(got, ns.ReportingRNNoiseFilter)
        store.assert_not_awaited()

    async def test_a_rate_it_cannot_handle_is_skipped_and_recorded(self) -> None:
        with patch.object(ns, "store_call_event", AsyncMock()) as store:
            got = await ns.build_noise_filter(self._on(), _ctx(), sample_rate=11025)
        assert got is None
        assert _recorded(store) == [
            ("noise_suppression.unavailable", {"reason": "unsupported_rate"})
        ]

    async def test_a_missing_engine_passes_audio_through_and_records_once(
        self,
    ) -> None:
        ctx = _ctx()
        with (
            patch.object(ns, "store_call_event", AsyncMock()) as store,
            patch("pipecat.audio.filters.rnnoise_filter.RNNoise", None),
        ):
            f = await ns.build_noise_filter(self._on(), ctx, sample_rate=8000)
            await f.start(8000)
            await f.start(8000)
            assert await f.filter(b"\x01\x02" * 80) == b"\x01\x02" * 80
        assert _recorded(store) == [
            ("noise_suppression.unavailable", {"reason": "engine_unavailable"})
        ]

    async def test_a_filter_that_raises_passes_audio_through_from_then_on(
        self,
    ) -> None:
        engine = MagicMock()
        engine.denoise_chunk.side_effect = RuntimeError("boom")
        with (
            patch.object(ns, "store_call_event", AsyncMock()) as store,
            patch("pipecat.audio.filters.rnnoise_filter.RNNoise", lambda **_: engine),
        ):
            f = await ns.build_noise_filter(self._on(), _ctx(), sample_rate=48000)
            await f.start(48000)
            pcm = b"\x01\x02" * 480
            assert await f.filter(pcm) == pcm
            assert await f.filter(pcm) == pcm
        assert engine.denoise_chunk.call_count == 1
        assert _recorded(store) == [
            ("noise_suppression.unavailable", {"reason": "filter_failed"})
        ]

    async def test_a_lost_record_never_raises(self) -> None:
        with patch.object(
            ns, "store_call_event", AsyncMock(side_effect=RuntimeError("db"))
        ):
            await ns.NoiseSuppressionUnavailability(_ctx()).record(
                NoiseSuppressionUnavailableReason.FILTER_FAILED
            )

    async def test_an_eval_or_database_less_call_stores_nothing(self) -> None:
        with patch.object(ns, "store_call_event", AsyncMock()) as store:
            await ns.NoiseSuppressionUnavailability(_ctx(records=False)).record(
                NoiseSuppressionUnavailableReason.FILTER_FAILED
            )
        store.assert_not_awaited()


def test_the_event_is_stored_only_and_its_reason_is_an_identifier() -> None:
    from turncall.services import redaction

    assert (
        CallEventType.NOISE_SUPPRESSION_UNAVAILABLE == "noise_suppression.unavailable"
    )
    assert redaction._IDENTIFIERS_BY_EVENT["noise_suppression.unavailable"] == {
        "reason"
    }
    assert {r.value for r in NoiseSuppressionUnavailableReason} == {
        "unsupported_rate",
        "engine_unavailable",
        "filter_failed",
    }


class TestEvalsSkipIt:
    def _target(self, **cfg) -> ResolvedTarget:
        return ResolvedTarget(
            project_id=uuid.uuid4(),
            agent=accepted(cfg),
            config_blob={},
            agent_id=uuid.uuid4(),
        )

    def test_a_warning_when_the_agent_has_it_on(self) -> None:
        got = warn_noise_suppression_skipped(
            self._target(noise_suppression={"enabled": True})
        )
        assert [w["code"] for w in got] == ["noise_suppression_skipped"]

    def test_no_warning_when_off(self) -> None:
        assert warn_noise_suppression_skipped(self._target()) == []


def test_the_demo_accepts_an_agent_with_it_on(tmp_path) -> None:
    from turncall.demo.agents import load_demo_agents

    agent = {
        "system_prompt": "hi",
        "tools": [{"name": "end_call", "description": "end"}],
        "noise_suppression": {"enabled": True},
    }
    path = tmp_path / "agents.json"
    path.write_text(json.dumps({"a": agent}))
    got = load_demo_agents(path, max_call_seconds=60)
    assert got["a"].config.noise_suppression.enabled is True
