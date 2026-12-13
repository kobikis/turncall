"""A WebRTC caller's microphone for aiortc: silence, or whatever it is given."""

from __future__ import annotations

import asyncio
import fractions
import time

import numpy as np

RATE = 48000
FRAME = RATE // 50  # 20 ms


class Mic:
    """Plays queued PCM16 mono at `RATE`, paced in real time; silence otherwise."""

    def __init__(self) -> None:
        from aiortc import MediaStreamTrack

        mic = self

        class Track(MediaStreamTrack):
            kind = "audio"

            async def recv(self):  # type: ignore[override]
                return await mic.next_frame()

        self.track = Track()
        self._pending = b""
        self._pts = 0
        self._started: float | None = None

    def play(self, pcm: bytes) -> None:
        self._pending += pcm

    def busy(self) -> bool:
        return bool(self._pending)

    async def next_frame(self):
        from av import AudioFrame

        if self._started is None:
            self._started = time.monotonic()
        # Paced in real time, as a microphone is.
        due = self._started + self._pts / RATE
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        chunk, self._pending = self._pending[: FRAME * 2], self._pending[FRAME * 2 :]
        chunk = chunk.ljust(FRAME * 2, b"\0")
        frame = AudioFrame.from_ndarray(
            np.frombuffer(chunk, dtype=np.int16).reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        self._pts += FRAME
        return frame
