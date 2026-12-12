"""AssemblyAI manual turns, over a fake socket (#569).

pipecat's service is driven exactly as the pipeline drives it — audio in, VAD
stop in, the server's `Turn` messages back — with only the WebSocket faked.
The server's side is scripted from AssemblyAI's documented manual mode: no turn
ends on its own, and each ForceEndpoint is answered by one final for the turn.
"""

import json

import pytest
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from websockets.protocol import State

from tests.conftest import creds
from turncall.domain.models import AgentConfig, STTConfig
from turncall.orchestrator.pipeline_factory import _create_stt_service

pytestmark = pytest.mark.unit

MANUAL_MODEL = "assemblyai-stt-3-7-realtime-agent"
GROUPS = ["555", "0142", "98"]


class FakeSocket:
    state = State.OPEN

    def __init__(self) -> None:
        self.sent: list[str | bytes] = []

    async def send(self, data) -> None:
        self.sent.append(data)

    def force_endpoints(self) -> int:
        return sum(
            1
            for m in self.sent
            if isinstance(m, str) and json.loads(m).get("type") == "ForceEndpoint"
        )


def _turn(transcript: str, *, final: bool, order: int = 0) -> dict:
    return {
        "type": "Turn",
        "turn_order": order,
        "turn_is_formatted": final,
        "end_of_turn": final,
        "transcript": transcript,
        "end_of_turn_confidence": 0.0,
        "words": [],
    }


async def _service() -> tuple[object, FakeSocket, list]:
    config = AgentConfig(stt=STTConfig(provider="assemblyai", model=MANUAL_MODEL))
    service = _create_stt_service(config, creds(assemblyai="k"), sample_rate=8000)
    socket = FakeSocket()
    service._websocket = socket
    pushed: list = []

    async def capture(frame, direction=FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    service.push_frame = capture
    return service, socket, pushed


async def test_a_vad_stop_sends_a_force_endpoint() -> None:
    service, socket, _ = await _service()
    assert socket.force_endpoints() == 0
    await service.process_frame(
        VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
    )
    assert socket.force_endpoints() == 1


async def test_a_number_read_in_digit_groups_is_one_final() -> None:
    """Pauses between groups are shorter than VAD's stop window, so VAD stops
    once, at the end. AssemblyAI ends nothing on the pauses, so the groups are
    interims and the one ForceEndpoint's answer is the whole number."""
    service, socket, pushed = await _service()
    spoken = ""
    for group in GROUPS:
        spoken = f"{spoken} {group}".strip()
        await service._handle_message(_turn(spoken, final=False))
    assert not [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert socket.force_endpoints() == 0

    await service.process_frame(
        VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
    )
    await service._handle_message(_turn("555 0142 98", final=True))

    finals = [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["555 0142 98"]
    assert len([f for f in pushed if isinstance(f, InterimTranscriptionFrame)]) == 3
    assert socket.force_endpoints() == 1
