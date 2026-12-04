"""Who transcribes the agent's audio for the judge (#502).

Moonshine stays the default; `deepgram` is a typed provider TurnCall ships a
factory for, named by a scenario's `judge.transcription` or by the platform
(`EVAL_BOT_TRANSCRIPTION_PROVIDER`). Narrowest wins, a block taken whole.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from aiohttp import web
from pydantic import ValidationError

from turncall.api.v1.schemas.evals import CreateEvalScenarioRequest
from turncall.config.settings import EvalSettings
from turncall.domain.enums import EvalModality
from turncall.evals import transcription
from turncall.evals.judges import JudgeUnavailable
from turncall.evals.run_warnings import warn_judge_changed
from turncall.evals.runner import _parse_for_run
from turncall.evals.scenario import ScenarioError
from turncall.evals.snapshots import harness_config
from turncall.services.credentials import Credentials, scope

pytestmark = pytest.mark.unit

DEEPGRAM_FACTORY = "turncall.evals.transcription.deepgram"
TURNS = [{"user": "hi", "expect": [{"event": "response", "text_contains": "hi"}]}]


def _settings(provider=None):
    return SimpleNamespace(
        evals=SimpleNamespace(
            judge_provider=None,
            judge_model=None,
            judge_temperature=None,
            simulator_provider=None,
            simulator_model=None,
            simulator_temperature=None,
            bot_transcription_provider=provider,
        )
    )


def _run(definition):
    return SimpleNamespace(
        id=uuid4(),
        scenario_id=uuid4(),
        scenario_name="hears",
        resolved_scenario={"definition": definition},
    )


def _transcriber(definition, provider=None, modality=EvalModality.AUDIO):
    _kind, parsed = _parse_for_run(_run(definition), modality, _settings(provider))
    return parsed.transcriber


class TestPrecedence:
    def test_moonshine_when_nothing_is_named(self) -> None:
        assert _transcriber({"turns": TURNS}) == {"service": "moonshine"}

    def test_the_platform_names_deepgram(self) -> None:
        assert _transcriber({"turns": TURNS}, "deepgram") == {
            "factory": DEEPGRAM_FACTORY
        }

    def test_a_scenario_naming_its_own_keeps_it_whole(self) -> None:
        """Its block wins, and nothing of the platform's is merged into it."""
        definition = {
            "turns": TURNS,
            "judge": {"transcription": {"service": "moonshine", "language": "es"}},
        }
        assert _transcriber(definition, "deepgram") == {
            "service": "moonshine",
            "language": "es",
        }

    def test_a_scenario_names_deepgram_with_its_model_and_language(self) -> None:
        definition = {
            "turns": TURNS,
            "judge": {
                "transcription": {
                    "provider": "deepgram",
                    "model": "nova-3-general",
                    "language": "es",
                }
            },
        }
        assert _transcriber(definition) == {
            "factory": DEEPGRAM_FACTORY,
            "model": "nova-3-general",
            "language": "es",
        }

    def test_the_platform_may_name_moonshine_and_changes_nothing(self) -> None:
        assert _transcriber({"turns": TURNS}, "moonshine") == {"service": "moonshine"}

    def test_a_text_run_transcribes_nothing(self) -> None:
        assert _transcriber({"turns": TURNS}, "deepgram", EvalModality.TEXT) is None


class TestTheBlockIsCheckedAtTheApi:
    @pytest.mark.parametrize(
        ("block", "says"),
        [
            ({"provider": "whisperx"}, "unknown judge.transcription provider"),
            ({"provider": "deepgram", "service": "moonshine"}, "both a provider"),
            ({"provider": "deepgram", "api_key": "dg"}, "not api_key"),
            ({"provider": "deepgram", "language": "klingon"}, "not a language code"),
        ],
    )
    def test_a_block_no_run_could_build_is_refused(self, block, says) -> None:
        with pytest.raises(ValidationError, match=says):
            CreateEvalScenarioRequest(
                name="hears",
                definition={"turns": TURNS, "judge": {"transcription": block}},
            )

    def test_an_unknown_service_on_an_audio_judge_is_refused(self) -> None:
        """Every run of it builds the block, so none ever ran."""
        with pytest.raises(ValidationError, match="a hosted transcriber is a provider"):
            CreateEvalScenarioRequest(
                name="hears",
                definition={
                    "turns": TURNS,
                    "judge": {"modality": "audio", "transcription": {"service": "x"}},
                },
            )

    def test_an_unknown_service_otherwise_is_kept_and_warned_about(self) -> None:
        """A text run never reads the block, so a definition stored before
        #502 may have run: accepted, the read warns, a text run still parses,
        and an audio run errors naming the block."""
        definition = {"turns": TURNS, "judge": {"transcription": {"service": "x"}}}
        CreateEvalScenarioRequest(name="hears", definition=definition)

        [warning] = transcription.warnings(definition)
        assert warning["code"] == "transcription_unbuildable"
        assert "audio run" in warning["message"]
        assert _transcriber(definition, modality=EvalModality.TEXT) is None
        with pytest.raises(ScenarioError, match="is not one pipecat builds"):
            _transcriber(definition)

    @pytest.mark.parametrize(
        "block",
        [
            {"provider": "deepgram", "model": "nova-3-general", "language": "en"},
            {"provider": "moonshine"},
            {"service": "whisper", "model": "small"},
        ],
    )
    def test_a_buildable_block_is_accepted(self, block) -> None:
        transcription.check({"judge": {"transcription": block}})

    def test_a_factory_is_still_refused(self) -> None:
        with pytest.raises(ValidationError, match="factory is not accepted"):
            CreateEvalScenarioRequest(
                name="hears",
                definition={
                    "turns": TURNS,
                    "judge": {"transcription": {"factory": DEEPGRAM_FACTORY}},
                },
            )


class TestThePlatformSetting:
    def test_it_takes_deepgram(self, monkeypatch) -> None:
        monkeypatch.setenv("EVAL_BOT_TRANSCRIPTION_PROVIDER", "deepgram")
        assert EvalSettings().bot_transcription_provider == "deepgram"

    def test_it_refuses_a_provider_it_does_not_know(self, monkeypatch) -> None:
        monkeypatch.setenv("EVAL_BOT_TRANSCRIPTION_PROVIDER", "whisperx")
        with pytest.raises(ValidationError):
            EvalSettings()

    def test_unset_is_none(self, monkeypatch) -> None:
        monkeypatch.delenv("EVAL_BOT_TRANSCRIPTION_PROVIDER", raising=False)
        assert EvalSettings().bot_transcription_provider is None


class TestTheSnapshot:
    def test_it_records_the_transcriber_by_provider(self) -> None:
        _kind, parsed = _parse_for_run(
            _run({"turns": TURNS}), EvalModality.AUDIO, _settings("deepgram")
        )
        harness = harness_config(parsed)
        assert harness["bot_transcription"] == {"factory": DEEPGRAM_FACTORY}
        assert harness["bot_transcription_provider"] == "deepgram"

    def test_moonshine_is_recorded_as_moonshine(self) -> None:
        _kind, parsed = _parse_for_run(
            _run({"turns": TURNS}), EvalModality.AUDIO, _settings()
        )
        assert harness_config(parsed)["bot_transcription_provider"] == "moonshine"

    def test_a_text_run_records_none(self) -> None:
        _kind, parsed = _parse_for_run(
            _run({"turns": TURNS}), EvalModality.TEXT, _settings("deepgram")
        )
        assert harness_config(parsed)["bot_transcription_provider"] is None


class TestJudgeChanged:
    @staticmethod
    def _previous(harness):
        return patch(
            "turncall.storage.repositories.eval_repo.last_judged_harness",
            AsyncMock(return_value=harness),
        )

    @staticmethod
    def _harness(provider, block):
        return {"bot_transcription_provider": provider, "bot_transcription": block}

    @pytest.mark.asyncio
    async def test_a_different_transcriber_warns(self) -> None:
        previous = self._harness("moonshine", {"service": "moonshine"})
        current = self._harness("deepgram", {"factory": DEEPGRAM_FACTORY})
        with self._previous(previous):
            warnings = await warn_judge_changed(AsyncMock(), _run({}), current)

        assert [w["code"] for w in warnings] == ["judge_changed"]
        assert warnings[0]["judge"]["bot_transcription_provider"] == {
            "previous": "moonshine",
            "current": "deepgram",
        }

    @pytest.mark.asyncio
    async def test_the_same_transcriber_says_nothing(self) -> None:
        same = self._harness("deepgram", {"factory": DEEPGRAM_FACTORY})
        with self._previous(dict(same)):
            assert await warn_judge_changed(AsyncMock(), _run({}), same) == []

    @pytest.mark.asyncio
    async def test_a_text_run_against_an_audio_one_is_not_a_change(self) -> None:
        """A text run transcribes nothing: switching modality is not the
        judge's transcriber changing."""
        audio = self._harness("deepgram", {"factory": DEEPGRAM_FACTORY})
        with self._previous(self._harness(None, None)):
            assert await warn_judge_changed(AsyncMock(), _run({}), audio) == []
        with self._previous(audio):
            text = self._harness(None, None)
            assert await warn_judge_changed(AsyncMock(), _run({}), text) == []

    @pytest.mark.asyncio
    async def test_a_snapshot_from_before_the_provider_key_matches_moonshine(
        self,
    ) -> None:
        """Rows written before #502 recorded the block but not the provider;
        the default compiles to the same block, so nothing is announced."""
        previous = {"bot_transcription": {"service": "moonshine"}}
        current = self._harness("moonshine", {"service": "moonshine"})
        with self._previous(previous):
            assert await warn_judge_changed(AsyncMock(), _run({}), current) == []


class TestTheDeepgramFactory:
    def test_no_key_at_any_level_names_what_is_missing(self) -> None:
        with (
            scope(Credentials(platform={"deepgram": ""})),
            pytest.raises(JudgeUnavailable, match="DEEPGRAM_API_KEY"),
        ):
            transcription.deepgram({})

    @pytest.mark.asyncio
    async def test_it_transcribes_on_the_projects_key(self, monkeypatch) -> None:
        """Over HTTP, against a stand-in for Deepgram's pre-recorded API: the
        project's key ahead of the platform's, the model and language sent."""
        seen: dict = {}

        async def listen(request: web.Request) -> web.Response:
            seen["auth"] = request.headers["Authorization"]
            seen["query"] = dict(request.query)
            seen["body"] = await request.read()
            return web.json_response(
                {
                    "results": {
                        "channels": [
                            {"alternatives": [{"transcript": "Paris, of course."}]}
                        ]
                    }
                }
            )

        app = web.Application()
        app.router.add_post("/v1/listen", listen)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            transcription, "DEEPGRAM_BASE_URL", f"http://127.0.0.1:{port}"
        )
        credentials = Credentials(
            platform={"deepgram": "platform-key"},
            project={"deepgram": {"api_key": "project-key"}},
        )
        try:
            with scope(credentials):
                stt = transcription.deepgram(
                    {"model": "nova-3-general", "language": "es"}
                )
            frames = [frame async for frame in stt.run_stt(b"RIFF-audio")]
        finally:
            from turncall.adapters.aiohttp_client import close_aiohttp_session

            await close_aiohttp_session()
            await runner.cleanup()

        assert seen["auth"] == "Token project-key"
        assert seen["query"]["model"] == "nova-3-general"
        assert seen["query"]["language"] == "es"
        assert seen["body"] == b"RIFF-audio"
        assert [getattr(f, "text", None) for f in frames] == ["Paris, of course."]


def test_an_unknown_provider_never_compiles() -> None:
    with pytest.raises(ScenarioError):
        transcription.compile_block({"provider": "whisperx"})
