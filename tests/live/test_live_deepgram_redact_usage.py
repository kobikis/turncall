"""#572 — Deepgram accepts `redact_usage` alongside keyterms.

TurnCall sends `redact_usage=true` for a project with redaction on, so its
keyterms stay out of Deepgram's usage records. Whether Deepgram takes the
parameter on the model family we send it with is Deepgram's rule, which the
hermetic suite cannot see change; skips without `DEEPGRAM_API_KEY`.
"""

import io
import math
import struct
import wave

import httpx
import pytest

pytestmark = [pytest.mark.live, pytest.mark.asyncio]

_LISTEN = "https://api.deepgram.com/v1/listen"


def _one_second_of_tone() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(
            b"".join(
                struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / 16000)))
                for i in range(16000)
            )
        )
    return buffer.getvalue()


async def test_nova_takes_redact_usage_beside_keyterms(deepgram_key: str) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{_LISTEN}?model=nova-3-general&keyterm=Acme&redact_usage=true",
            headers={
                "Authorization": f"Token {deepgram_key}",
                "Content-Type": "audio/wav",
            },
            content=_one_second_of_tone(),
        )
    assert response.status_code == 200, response.text[:200]
