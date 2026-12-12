"""A voice that is slow to its first audio, against pipecat 1.18 and the TTS
failover (#570, ADR-0037).

Before 1.18 a context whose first audio came later than `stop_frame_timeout_s`
timed out as silent, so with TurnCall's write-off after one reply a slow but
working voice was written off. pipecat 1.18 keeps a context alive while its
request is running (`_synthesizing_context_ids`) — for a voice that synthesizes
by request (xAI's, Deepgram's HTTP-style `run_tts`); a WebSocket voice
(Cartesia, ElevenLabs) answers on a socket, has no request, and is still
timed out. TurnCall carries no compensation for the old behaviour, so none is
removed: what stays is the write-off after one reply that really ends silent,
and the last member of a group never being written off.

The voice is pipecat's own `XAIHttpTTSService` against a local HTTP server
that answers after a delay, or never with audio.
"""

import asyncio
from collections.abc import AsyncIterator

import pytest
from aiohttp import web
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.xai.tts import XAIHttpTTSService
from pipecat.tests.utils import SleepFrame, run_test

from tests.failover_fakes import FakeTTS, watch_failovers
from turncall.orchestrator.failover import FailoverTTS

pytestmark = pytest.mark.unit

_STOP_TIMEOUT = 0.5
_SLOW = 1.3  # well past stop_frame_timeout_s, and not a multiple of it
_PCM = b"\x00\x01" * 480


class _Xai:
    """A local xAI TTS endpoint: `delay` seconds to the first audio, or
    with `silent` a 200 with no audio at all."""

    def __init__(self, delay: float = 0.0, silent: bool = False) -> None:
        self.delay = delay
        self.silent = silent
        self.requests = 0

    async def handle(self, _request: web.Request) -> web.StreamResponse:
        self.requests += 1
        response = web.StreamResponse()
        await response.prepare(_request)
        await asyncio.sleep(self.delay)
        if not self.silent:
            await response.write(_PCM)
        await response.write_eof()
        return response


async def _serve(xai: _Xai) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_post("/tts", xai.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}/tts"
    finally:
        await runner.cleanup()


def _voice(url: str, **kwargs: object) -> XAIHttpTTSService:
    return XAIHttpTTSService(
        api_key="xai-test",
        base_url=url,
        sample_rate=24000,
        stop_frame_timeout_s=_STOP_TIMEOUT,
        **kwargs,
    )


def _chunks(frames: list) -> int:
    return len([f for f in frames if isinstance(f, TTSAudioRawFrame)])


async def test_pipecat_does_not_report_a_late_first_audio_as_none():
    """The pin: pipecat's own service, no failover group around it. Its first
    audio comes 1.3 s after the request, well past the stop timeout."""
    async for url in _serve(_Xai(delay=_SLOW)):
        service = _voice(url, max_consecutive_zero_audio_contexts=1)

        down, up = await run_test(
            service,
            frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=_SLOW + 0.8)],
        )

    assert _chunks(down) >= 1
    assert not [f for f in up if isinstance(f, ErrorFrame)]
    assert service.is_usable


async def test_a_slow_but_working_member_is_not_written_off():
    xai = _Xai(delay=_SLOW)
    async for url in _serve(xai):
        backup = FakeTTS()
        slow = _voice(url, max_consecutive_zero_audio_contexts=1)
        group = FailoverTTS([("xai/eve", slow), ("b/2", backup)])
        seen = watch_failovers(group)

        down, _up = await run_test(
            group,
            frames_to_send=[
                TTSSpeakFrame("Hello."),
                SleepFrame(sleep=_SLOW + 0.5),
                TTSSpeakFrame("Anything else?"),
                SleepFrame(sleep=_SLOW + 0.8),
            ],
        )

    assert seen == []
    assert backup.spoken == []
    assert xai.requests == 2
    assert _chunks(down) >= 2


async def test_a_voice_that_really_is_silent_is_written_off_after_one_reply():
    async for url in _serve(_Xai(silent=True)):
        backup = FakeTTS()
        silent = _voice(url, max_consecutive_zero_audio_contexts=1)
        group = FailoverTTS([("xai/eve", silent), ("b/2", backup)])
        seen = watch_failovers(group)

        await run_test(
            group,
            frames_to_send=[
                TTSSpeakFrame("Hello."),
                SleepFrame(sleep=_STOP_TIMEOUT + 1.0),
            ],
        )

    assert [s[:2] for s in seen] == [("xai/eve", "b/2")]
    assert backup.spoken == ["Hello."]


async def test_the_last_member_is_never_written_off():
    """Built as the pipeline factory builds a group: the first member written
    off after one silent reply, the last on pipecat's default. Both are silent:
    the first is replaced, and the last stays the call's however many replies
    end silent, since writing it off would leave nobody to speak."""
    async for url in _serve(_Xai(silent=True)):
        first = _voice(url, max_consecutive_zero_audio_contexts=1)
        last = _voice(url)
        group = FailoverTTS([("a/1", first), ("b/2", last)])
        seen = watch_failovers(group)

        await run_test(
            group,
            frames_to_send=[
                TTSSpeakFrame("One."),
                SleepFrame(sleep=_STOP_TIMEOUT + 1.0),
                TTSSpeakFrame("Two."),
                SleepFrame(sleep=_STOP_TIMEOUT + 1.0),
            ],
        )

    assert [s[:2] for s in seen] == [("a/1", "b/2")]
    assert group.strategy.active_service is last
    assert last.is_usable
