"""`tts.provider: "openai"` on pipecat's `OpenAIRealtimeTTSService` (#555).

OpenAI shuts the Speech API (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`) down on
2027-01-06. A stored agent still names those models and the Speech API's
voices; pipecat validates neither, so TurnCall reads them as unset and the
agent read says so.
"""

from datetime import date
from typing import Any

import pytest
from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory

from tests.conftest import creds
from tests.unit.test_tts_pronunciations import METFORMIN
from turncall.domain.models import AgentConfig, TTSConfig
from turncall.orchestrator.call_session import provider_of
from turncall.orchestrator.config_warnings import config_warnings
from turncall.orchestrator.pipeline_factory import (
    _create_tts_service,
    _create_tts_stage,
)
from turncall.services.openai_tts import FALLBACK_VOICE, SUPPORTED_VOICES

pytestmark = pytest.mark.unit

BEFORE = date(2027, 1, 5)
ON = date(2027, 1, 6)
PIPECAT_DEFAULT_MODEL = "gpt-realtime-2.1-mini"


def _config(**tts: Any) -> AgentConfig:
    return AgentConfig.model_validate(
        {"system_prompt": "hi", "tts": {"provider": "openai", **tts}}
    )


def _service(**tts: Any) -> OpenAIRealtimeTTSService:
    return _create_tts_service(_config(**tts), creds("sk-test"))


class TestService:
    def test_the_primary_voice_is_the_realtime_service(self) -> None:
        assert isinstance(_service(), OpenAIRealtimeTTSService)

    def test_every_failover_member_is_the_realtime_service(self) -> None:
        config = AgentConfig.model_validate(
            {
                "tts": {
                    "provider": "openai",
                    "failover": [{"provider": "openai"}, {"provider": "openai"}],
                }
            }
        )
        group = _create_tts_stage(config, creds("sk-test"))
        assert [type(s) for s in group.services] == [OpenAIRealtimeTTSService] * 3

    def test_our_pinned_default_is_pipecats(self) -> None:
        """The retirement table names the model that runs; it is pipecat's."""
        assert _service().Settings is OpenAIRealtimeTTSService.Settings
        bare = OpenAIRealtimeTTSService(api_key="k")
        assert bare._settings.model == PIPECAT_DEFAULT_MODEL
        assert bare._settings.voice == "marin"  # never what an unset voice gets


class TestModel:
    @pytest.mark.parametrize("model", ["tts-1", "tts-1-hd", "gpt-4o-mini-tts", ""])
    def test_speech_api_names_and_unset_send_no_model(self, model: str) -> None:
        assert _service(model=model)._settings.model == PIPECAT_DEFAULT_MODEL

    def test_the_cross_provider_default_is_not_a_model(self) -> None:
        assert _service()._settings.model == PIPECAT_DEFAULT_MODEL

    def test_any_other_model_passes_through(self) -> None:
        assert _service(model="gpt-realtime-2")._settings.model == "gpt-realtime-2"

    def test_a_failover_member_reads_its_own_speech_api_model(self) -> None:
        config = AgentConfig.model_validate(
            {
                "tts": {
                    "provider": "openai",
                    "failover": [{"provider": "openai", "model": "tts-1-hd"}],
                }
            }
        )
        group = _create_tts_stage(config, creds("sk-test"))
        assert [s._settings.model for s in group.services] == [
            PIPECAT_DEFAULT_MODEL
        ] * 2


class TestVoice:
    def test_the_voice_set_is_one_place_and_has_no_speech_api_only_voices(self) -> None:
        assert {"alloy", "marin", "cedar"} <= SUPPORTED_VOICES
        assert not {"fable", "nova", "onyx"} & SUPPORTED_VOICES

    @pytest.mark.parametrize("voice", sorted(SUPPORTED_VOICES))
    def test_a_supported_voice_passes_through(self, voice: str) -> None:
        assert _service(voice=voice)._settings.voice == voice

    @pytest.mark.parametrize("voice", ["fable", "nova", "onyx", "Brian"])
    def test_an_unsupported_voice_runs_alloy(self, voice: str) -> None:
        assert _service(voice=voice)._settings.voice == FALLBACK_VOICE == "alloy"

    def test_no_voice_sends_alloy_explicitly(self) -> None:
        assert _service()._settings.voice == "alloy"
        assert _service(voice="")._settings.voice == "alloy"

    def test_failover_members_are_read_the_same_way(self) -> None:
        config = AgentConfig.model_validate(
            {
                "tts": {
                    "provider": "openai",
                    "voice": "marin",
                    "failover": [
                        {"provider": "openai", "voice": "onyx"},
                        {"provider": "openai"},
                    ],
                }
            }
        )
        group = _create_tts_stage(config, creds("sk-test"))
        assert [s._settings.voice for s in group.services] == [
            "marin",
            "alloy",
            "alloy",
        ]


class TestExtra:
    def test_the_realtime_settings_are_copied_by_name(self) -> None:
        svc = _service(
            extra={"instructions": "Warm.", "speed": 1.2, "reasoning_effort": "low"}
        )
        assert svc._settings.instructions == "Warm."
        assert svc._settings.speed == 1.2
        assert svc._settings.reasoning_effort == "low"

    def test_reasoning_effort_stays_minimal_unless_set(self) -> None:
        assert _service()._settings.reasoning_effort == "minimal"

    def test_tts_speed_is_sent_and_beats_the_extra_one(self) -> None:
        assert _service(speed=1.3, extra={"speed": 0.8})._settings.speed == 1.3

    def test_any_other_key_is_warned_about_and_dropped(self) -> None:
        from loguru import logger

        lines: list[str] = []
        sink = logger.add(lambda m: lines.append(str(m)), level="WARNING")
        try:
            svc = _service(extra={"response_format": "wav", "speed": 1.1})
        finally:
            logger.remove(sink)
        assert svc._settings.extra == {}
        assert svc._settings.speed == 1.1
        assert any(
            "tts_extra_dropped" in line and "response_format" in line for line in lines
        )


class TestBounds:
    def test_a_reply_quiet_for_ten_seconds_is_closed(self) -> None:
        """The Speech API client's 10 s read timeout, as the audio context's."""
        assert _service()._stop_frame_timeout_s == 10.0

    def test_the_failover_write_off_still_reaches_it(self) -> None:
        config = AgentConfig.model_validate(
            {"tts": {"provider": "openai", "failover": [{"provider": "openai"}]}}
        )
        group = _create_tts_stage(config, creds("sk-test"))
        first, last = group.services
        assert first._max_consecutive_zero_audio_contexts == 1
        assert last._stop_frame_timeout_s == 10.0


class TestErrors:
    async def test_a_wrong_key_is_an_authentication_error_naming_openai(self) -> None:
        """Reported as `key_rejected` by the call session: pipecat classifies
        the socket's 401 itself, and the vendor is read off the module."""
        from websockets.asyncio.server import serve

        def refuse(connection, request):
            return connection.respond(401, "Unauthorized\n")

        async def never(connection) -> None:
            async for _ in connection:
                pass

        async with serve(never, "127.0.0.1", 0, process_request=refuse) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            svc = OpenAIRealtimeTTSService(
                api_key="sk-wrong", base_url=f"ws://127.0.0.1:{port}"
            )
            _down, up = await run_test(
                svc, frames_to_send=[TTSSpeakFrame("Hi."), SleepFrame(sleep=0.3)]
            )
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors
        assert errors[0].category == ErrorCategory.AUTHENTICATION
        assert provider_of(svc) == "openai"


class TestRetiringWarning:
    def _warn(self, config: AgentConfig, today: date) -> list[dict]:
        return [
            w
            for w in config_warnings(config, today=today)
            if w["code"] == "model_retiring"
        ]

    def test_a_speech_api_model_is_warned_in_the_existing_shape(self) -> None:
        (warning,) = self._warn(_config(model="tts-1"), BEFORE)
        assert warning["model"] == "tts-1"
        assert warning["field"] == "tts.model"
        assert warning["retires_on"] == "2027-01-06"
        assert warning["replacement"] == PIPECAT_DEFAULT_MODEL
        assert set(warning) == {
            "code",
            "message",
            "model",
            "retires_on",
            "replacement",
            "field",
        }

    def test_every_failover_member_is_warned_with_its_own_field(self) -> None:
        config = AgentConfig.model_validate(
            {
                "tts": {
                    "provider": "openai",
                    "failover": [
                        {"provider": "openai", "model": "gpt-4o-mini-tts"},
                        {"provider": "openai", "model": "gpt-realtime-2"},
                        {"provider": "openai", "model": "tts-1-hd"},
                    ],
                }
            }
        )
        fields = [w["field"] for w in self._warn(config, BEFORE)]
        assert fields == ["tts.failover[0].model", "tts.failover[2].model"]

    def test_it_is_shown_until_the_shutdown_and_not_on_it(self) -> None:
        assert self._warn(_config(model="tts-1"), BEFORE)
        assert not self._warn(_config(model="tts-1"), ON)

    def test_another_model_or_provider_is_not_warned(self) -> None:
        assert not self._warn(_config(model="gpt-realtime-2"), BEFORE)
        other = AgentConfig(tts=TTSConfig(provider="elevenlabs", model="tts-1"))
        assert not self._warn(other, BEFORE)


class TestVoiceWarning:
    def _warn(self, config: AgentConfig) -> list[dict]:
        return [
            w for w in config_warnings(config) if w["code"] == "tts_voice_unsupported"
        ]

    def test_it_names_the_field_the_voice_and_alloy(self) -> None:
        (warning,) = self._warn(_config(voice="fable"))
        assert warning["field"] == "tts.voice"
        assert "'fable'" in warning["message"]
        assert "'alloy' runs instead" in warning["message"]

    def test_each_failover_member_is_named(self) -> None:
        config = AgentConfig.model_validate(
            {
                "tts": {
                    "provider": "openai",
                    "voice": "marin",
                    "failover": [{"provider": "openai", "voice": "onyx"}],
                }
            }
        )
        (warning,) = self._warn(config)
        assert warning["field"] == "tts.failover[0].voice"
        assert "'onyx'" in warning["message"]

    def test_supported_unset_and_other_providers_are_quiet(self) -> None:
        assert not self._warn(_config(voice="cedar"))
        assert not self._warn(_config())
        assert not self._warn(
            AgentConfig(tts=TTSConfig(provider="cartesia", voice="fable"))
        )

    def test_the_build_logs_the_same_sentence(self) -> None:
        from loguru import logger

        (warning,) = self._warn(_config(voice="nova"))
        lines: list[str] = []
        sink = logger.add(lambda m: lines.append(str(m)), level="WARNING")
        try:
            _service(voice="nova")
        finally:
            logger.remove(sink)
        assert any(warning["message"] in line for line in lines)


class TestPronunciations:
    def test_openai_still_reads_none_of_them(self) -> None:
        config = _config(pronunciations=METFORMIN)
        (warning,) = [
            w
            for w in config_warnings(config)
            if w["code"] == "pronunciations_unreadable"
        ]
        assert "openai" in warning["message"]
