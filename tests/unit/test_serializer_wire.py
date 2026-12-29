"""What each carrier serializer puts on the wire, frame by frame (ADR-0038).

Pipecat 1.19 changed the serializer contract: `serialize()` and
`deserialize()` return lists (empty when there is nothing to send or nothing
received), and a WebSocket transport hands its serializer *every* frame it
writes, not only audio, transport messages, end and interruption frames.

These pin the exact wire messages TurnCall sent before the bump, and that a
frame a serializer doesn't send gives an empty list. Each serializer returns
the list itself: pipecat 1.19 wraps a single payload or `None` into one with a
deprecation warning, a shim that goes in 2.0, so each case is also checked
against the method as TurnCall wrote it.

Transfers and hang-ups are carrier REST (Twilio) and ARI (Asterisk) commands,
never wire messages: the frames a call ends with send nothing.
"""

import inspect
import json
from typing import Any

import pytest
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    OutputDTMFUrgentFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TextFrame,
    TTSTextFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

from turncall.orchestrator.asterisk_serializer import AsteriskFrameSerializer
from turncall.orchestrator.serializer import TwilioFrameSerializer

pytestmark = pytest.mark.unit

# 20 ms of digital silence at 8 kHz: 160 PCM16 zeros, 160 μ-law 0xFF bytes.
SILENCE_PCM = b"\x00\x00" * 160
SILENCE_ULAW = b"\xff" * 160
# base64 of 160 0xFF bytes: 53 whole "////" groups, then one byte left over.
SILENCE_ULAW_B64 = "/" * 212 + "/w=="


def _audio_out(audio: bytes = SILENCE_PCM) -> OutputAudioRawFrame:
    return OutputAudioRawFrame(audio=audio, sample_rate=8000, num_channels=1)


def _frames_never_sent() -> list[Frame]:
    """Frames 1.19's WebSocket transports now hand the serializer too."""
    return [
        EndFrame(),
        CancelFrame(),
        TextFrame(text="hello"),
        TTSTextFrame(text="hello", text_type="sentence"),
        OutputDTMFFrame(button=KeypadEntry.ONE),
        OutputDTMFUrgentFrame(button=KeypadEntry.POUND),
        OutputTransportMessageFrame(message={"type": "x"}),
        OutputTransportMessageUrgentFrame(message={"type": "x"}),
    ]


async def _own(serializer: FrameSerializer, name: str, arg: Any) -> Any:
    """The method as TurnCall wrote it, past pipecat 1.19's list shim."""
    method = inspect.unwrap(getattr(type(serializer), name))
    return await method(serializer, arg)


async def _serialize(serializer: FrameSerializer, frame: Frame) -> list:
    own = await _own(serializer, "serialize", frame)
    assert isinstance(own, list), f"serialize({type(frame).__name__}) -> {own!r}"
    sent = await serializer.serialize(frame)
    assert sent == own
    return sent


async def _deserialize(serializer: FrameSerializer, data: str | bytes) -> list:
    own = await _own(serializer, "deserialize", data)
    assert isinstance(own, list), f"deserialize({data!r}) -> {own!r}"
    return await serializer.deserialize(data)


def _twilio_media(payload: str) -> str:
    return json.dumps({"event": "media", "media": {"payload": payload}})


class TestTwilioSends:
    async def test_audio_as_a_media_message(self) -> None:
        sent = await _serialize(TwilioFrameSerializer(stream_sid="MZ1"), _audio_out())
        assert [json.loads(m) for m in sent] == [
            {
                "event": "media",
                "streamSid": "MZ1",
                "media": {"payload": SILENCE_ULAW_B64},
            }
        ]

    async def test_an_interruption_as_a_clear(self) -> None:
        sent = await _serialize(
            TwilioFrameSerializer(stream_sid="MZ1"), InterruptionFrame()
        )
        assert sent == ['{"event": "clear", "streamSid": "MZ1"}']

    async def test_nothing_before_the_stream_starts(self) -> None:
        serializer = TwilioFrameSerializer()
        assert await _serialize(serializer, _audio_out()) == []
        assert await _serialize(serializer, InterruptionFrame()) == []

    async def test_nothing_for_an_empty_audio_frame(self) -> None:
        assert (
            await _serialize(TwilioFrameSerializer(stream_sid="MZ1"), _audio_out(b""))
            == []
        )

    @pytest.mark.parametrize(
        "frame", _frames_never_sent(), ids=lambda f: type(f).__name__
    )
    async def test_nothing_for_any_other_frame(self, frame: Frame) -> None:
        assert await _serialize(TwilioFrameSerializer(stream_sid="MZ1"), frame) == []

    def test_marks_and_clears_keep_their_form(self) -> None:
        serializer = TwilioFrameSerializer(stream_sid="MZ1")
        assert (
            serializer.build_clear_message() == '{"event": "clear", "streamSid": "MZ1"}'
        )
        assert serializer.build_mark_message("end") == (
            '{"event": "mark", "streamSid": "MZ1", "mark": {"name": "end"}}'
        )


class TestTwilioReceives:
    async def test_media_as_one_audio_frame(self) -> None:
        received = await _deserialize(
            TwilioFrameSerializer(), _twilio_media(SILENCE_ULAW_B64)
        )
        assert len(received) == 1
        (frame,) = received
        assert isinstance(frame, InputAudioRawFrame)
        assert (frame.audio, frame.sample_rate, frame.num_channels) == (
            SILENCE_PCM,
            8000,
            1,
        )

    async def test_start_as_nothing_but_the_streams_metadata(self) -> None:
        serializer = TwilioFrameSerializer()
        start = {
            "event": "start",
            "start": {
                "streamSid": "MZ9",
                "callSid": "CA9",
                "customParameters": {
                    "call_id": "c",
                    "project_id": "p",
                    "agent_id": "a",
                },
            },
        }
        assert await _deserialize(serializer, json.dumps(start)) == []
        assert serializer.stream_sid == "MZ9"
        assert serializer.metadata is not None
        assert serializer.metadata.call_sid == "CA9"

    @pytest.mark.parametrize(
        "message",
        [
            {"event": "connected"},
            {"event": "mark", "mark": {"name": "end"}},
            {"event": "dtmf", "dtmf": {"digit": "1"}},
            {"event": "stop"},
            {"event": "something-new"},
            {"event": "media", "media": {}},
        ],
        ids=lambda m: m["event"],
    )
    async def test_nothing_for_any_other_event(self, message: dict) -> None:
        assert await _deserialize(TwilioFrameSerializer(), json.dumps(message)) == []

    async def test_bytes_like_text(self) -> None:
        received = await _deserialize(
            TwilioFrameSerializer(), _twilio_media(SILENCE_ULAW_B64).encode()
        )
        assert [type(f) for f in received] == [InputAudioRawFrame]


class TestAsteriskSends:
    async def test_audio_as_whole_ulaw_frames(self) -> None:
        sent = await _serialize(AsteriskFrameSerializer(), _audio_out())
        assert sent == [SILENCE_ULAW]

    async def test_a_short_frame_padded_with_ulaw_silence(self) -> None:
        # 10 samples of PCM zero, padded to one 160-byte frame.
        sent = await _serialize(AsteriskFrameSerializer(), _audio_out(b"\x00\x00" * 10))
        assert sent == [SILENCE_ULAW]

    async def test_an_interruption_as_flush_media(self) -> None:
        assert await _serialize(AsteriskFrameSerializer(), InterruptionFrame()) == [
            "FLUSH_MEDIA"
        ]

    @pytest.mark.parametrize(
        "frame", _frames_never_sent(), ids=lambda f: type(f).__name__
    )
    async def test_nothing_for_any_other_frame(self, frame: Frame) -> None:
        assert await _serialize(AsteriskFrameSerializer(), frame) == []


class TestAsteriskReceives:
    async def test_media_as_one_audio_frame(self) -> None:
        received = await _deserialize(AsteriskFrameSerializer(), SILENCE_ULAW)
        assert len(received) == 1
        (frame,) = received
        assert isinstance(frame, InputAudioRawFrame)
        assert (frame.audio, frame.sample_rate, frame.num_channels) == (
            SILENCE_PCM,
            8000,
            1,
        )

    async def test_a_dtmf_end_as_a_keypress(self) -> None:
        received = await _deserialize(
            AsteriskFrameSerializer(), json.dumps({"event": "DTMF_END", "digit": "#"})
        )
        assert [type(f) for f in received] == [InputDTMFFrame]
        assert received[0].button == KeypadEntry.POUND

    @pytest.mark.parametrize(
        "data",
        [
            json.dumps({"event": "DTMF_END", "digit": "X"}),
            json.dumps({"event": "MEDIA_START", "format": "ulaw"}),
            json.dumps({"event": "MEDIA_XOFF"}),
            "FLUSH_MEDIA",
        ],
        ids=["bad-digit", "media-start", "xoff", "plain-text"],
    )
    async def test_nothing_for_anything_else(self, data: str) -> None:
        assert await _deserialize(AsteriskFrameSerializer(), data) == []
