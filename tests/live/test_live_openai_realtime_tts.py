"""OpenAI TTS on the Realtime API against OpenAI's servers (#555).

The unit tests script the socket; this is the check that the script matches:
that the built service connects, that the explicit `alloy` and the default
model are accepted, and that it speaks. Skips without `OPENAI_API_KEY`.
"""

import pytest
from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.tests.utils import SleepFrame, run_test
from tests.conftest import creds

from turncall.domain.models import AgentConfig, TTSConfig
from turncall.orchestrator.pipeline_factory import _create_tts_service

pytestmark = [pytest.mark.live, pytest.mark.asyncio]


async def test_the_built_voice_speaks(openai_key: str) -> None:
    # A Speech API model and a Speech API-only voice, as stored agents hold.
    config = AgentConfig(tts=TTSConfig(provider="openai", model="tts-1", voice="fable"))
    tts = _create_tts_service(config, creds(openai_key))

    down, _up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("The quick brown fox."), SleepFrame(sleep=6)],
    )

    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio, "the Realtime TTS returned no audio"
