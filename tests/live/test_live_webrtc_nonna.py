"""A real WebRTC call to Nonna Receptionist, cascade and S2S, on the running local stack.

Evals stop at the transport: they never carry audio over a peer connection.
This places the call the builder's Test tab places — `/v1/webrtc/connect` with
the agent backend's call-init, so call-init, the inline config and agent
acceptance run too — from an aiortc peer that speaks Deepgram-synthesized
lines and transcribes what it actually hears. It tests the platform, not
Nonna's wording: the checks on her replies are keywords, loose on purpose —
the reservation's only as strict as her prompt's order of questions.

The S2S case is the same agent switched to `pipeline_mode: "s2s"` (OpenAI
Realtime), served inline by a call-init of the test's own on loopback: the
builder only ever answers with her cascade config.

Needs the stack up (`make docker-up`, the Nonna agent backend on :9015) and,
in `.env`: TURNCALL_API_KEY (the agent's project key), NONNA_CALL_INIT_SECRET
(the backend's call_init_secret in the builder database), DEEPGRAM_API_KEY.
Skips, naming what is missing, otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import pytest
import uvicorn
from tests.harness.webrtc_mic import RATE, Mic
from tests.live.conftest import require

pytestmark = [pytest.mark.live, pytest.mark.asyncio]

DEEPGRAM = "https://api.deepgram.com/v1"
CALLER_VOICE = "aura-2-thalia-en"  # not Nonna's, so the two never blur
# ponytail: one fixed level for "the agent is speaking", tuned on Nonna's room
# (ambience at 0.3). Make it relative to a measured floor if the room changes.
SPEECH_RMS = 1500
SMOOTH_FRAMES = 10  # 200 ms: the room's clatter spikes a single frame, not a median
QUIET_SECS = 2.0  # a pause between two sentences of one reply runs ~1s
TURN_TIMEOUT = 20.0  # for her reply to start
SPEECH_TIMEOUT = 60.0  # for it to end: a menu read aloud runs past 20 s


class Ear:
    """What the caller hears: every frame, as mono PCM16 at RATE, and its level
    (the median RMS of the last SMOOTH_FRAMES frames)."""

    def __init__(self) -> None:
        self.pcm = bytearray()
        self.levels: list[tuple[float, int]] = []
        self._rms: list[int] = []

    async def listen(self, track) -> None:
        from aiortc.mediastreams import MediaStreamError

        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            channels = len(frame.layout.channels)
            mono = frame.to_ndarray().reshape(-1, channels)[:, 0].astype(np.int16)
            if frame.sample_rate != RATE:
                raise AssertionError(f"heard {frame.sample_rate} Hz, expected {RATE}")
            pcm = mono.tobytes()
            self.pcm += pcm
            self._rms.append(int(np.sqrt(np.mean(mono.astype(np.float64) ** 2))))
            level = int(np.median(self._rms[-SMOOTH_FRAMES:]))
            self.levels.append((time.monotonic(), level))

    async def until_spoken(self, since: float) -> None:
        """Wait for speech after `since` and then QUIET_SECS of none."""
        deadline = time.monotonic() + SPEECH_TIMEOUT
        while time.monotonic() < deadline:
            loud = [t for t, rms in self.levels if t > since and rms > SPEECH_RMS]
            if loud and time.monotonic() - loud[-1] > QUIET_SECS:
                return
            await asyncio.sleep(0.05)
        peak = max((rms for t, rms in self.levels if t > since), default=0)
        raise TimeoutError(f"no finished agent speech (peak rms {peak})")


@dataclass(frozen=True)
class Stack:
    api: str
    call_init: str
    # Kept out of repr: pytest prints a failing test's arguments.
    api_key: str = field(repr=False)
    call_init_secret: str = field(repr=False)
    deepgram: str = field(repr=False)


def stack_from_env(prefix: str, api_key_var: str, default_port: int) -> Stack:
    """The stack one agent's calls need, from `.env`; a skip naming what is
    missing or down. `prefix` names the agent's call-init variables."""
    api = os.environ.get("TURNCALL_API_URL", "http://localhost:8090")
    call_init = os.environ.get(
        f"{prefix}_CALL_INIT_URL",
        f"http://host.docker.internal:{default_port}/call-init",
    )
    env = Stack(
        api=api,
        call_init=call_init,
        api_key=require(api_key_var),
        call_init_secret=require(f"{prefix}_CALL_INIT_SECRET"),
        deepgram=require("DEEPGRAM_API_KEY"),
    )
    # TurnCall reaches the backend from inside docker; the test from the host.
    parts = urlsplit(call_init)
    host_side = urlunsplit(
        parts._replace(netloc=parts.netloc.replace("host.docker.internal", "localhost"))
    )
    for name, url in (("TurnCall", f"{api}/live"), (f"{prefix} call-init", host_side)):
        try:
            httpx.get(url, timeout=3)
        except httpx.HTTPError:
            pytest.skip(f"{name} is not reachable at {url}")
    return env


@pytest.fixture
def stack() -> Stack:
    return stack_from_env("NONNA", "TURNCALL_API_KEY", 9015)


async def speak(http: httpx.AsyncClient, key: str, text: str) -> bytes:
    response = await http.post(
        f"{DEEPGRAM}/speak",
        params={
            "model": CALLER_VOICE,
            "encoding": "linear16",
            "sample_rate": RATE,
            "container": "none",
        },
        headers={"Authorization": f"Token {key}"},
        json={"text": text},
        timeout=30,
    )
    response.raise_for_status()
    return response.content


async def transcribe(http: httpx.AsyncClient, key: str, pcm: bytes) -> str:
    response = await http.post(
        f"{DEEPGRAM}/listen",
        params={
            "model": "nova-3",
            "encoding": "linear16",
            "sample_rate": RATE,
            "keyterm": "Nonna",
        },
        headers={"Authorization": f"Token {key}", "Content-Type": "audio/l16"},
        content=pcm,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["results"]["channels"][0]["alternatives"][0]["transcript"]


class Call:
    """The call as TurnCall records it, read over its API."""

    def __init__(self, http: httpx.AsyncClient, call_id: str) -> None:
        self.http = http
        self.call_id = call_id

    async def assistant_lines(self) -> list[str]:
        response = await self.http.get(
            f"/v1/calls/{self.call_id}/events",
            params={"event_type": "transcript.final"},
        )
        response.raise_for_status()
        return [
            e["payload"]["text"]
            for e in response.json()["data"]
            if e["payload"].get("role") == "assistant"
        ]

    async def says(self, words: tuple[str, ...], *, after: int = 0) -> str:
        """The first agent line past the first `after` holding any of `words`.

        Not just the next line: a filler ("let me check") or an idle check-in
        can come first.
        """
        deadline = time.monotonic() + TURN_TIMEOUT
        lines: list[str] = []
        while time.monotonic() < deadline:
            lines = await self.assistant_lines()
            for line in lines[after:]:
                if any(word in line.lower() for word in words):
                    return line
            await asyncio.sleep(0.25)
        raise TimeoutError(f"the agent never said any of {words}: {lines}")

    async def ended(self, timeout: float = 30.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            response = await self.http.get(f"/v1/calls/{self.call_id}")
            response.raise_for_status()
            call = response.json()["data"]
            if call.get("ended_reason"):
                return call
            await asyncio.sleep(0.5)
        raise TimeoutError("the call never ended")

    async def tools_called(self) -> list[str]:
        response = await self.http.get(f"/v1/tools/invocations/{self.call_id}")
        response.raise_for_status()
        return [row["tool_name"] for row in response.json()["data"]]


@dataclass
class Conversation:
    """One call to Nonna, past her greeting: the caller says a line and waits
    for her answer."""

    call: Call
    ear: Ear
    mic: Mic
    lines: dict[str, bytes]

    async def ask(self, line: str, expect: tuple[str, ...]) -> str:
        """Say `line`, return her first reply holding any of `expect`, once she
        has finished saying it."""
        before = len(await self.call.assistant_lines())
        self.mic.play(self.lines[line])
        while self.mic.busy():
            await asyncio.sleep(0.05)
        said = time.monotonic()
        reply = await self.call.says(expect, after=before)
        await self.ear.until_spoken(since=said)
        return reply.lower()

    async def hang_up_with(self, line: str) -> tuple[dict, list[str]]:
        """Say goodbye; the call as TurnCall ended it, and the tools it ran."""
        self.mic.play(self.lines[line])
        ended = await self.call.ended()
        return ended, await self.call.tools_called()


@dataclass(frozen=True)
class Route:
    """Where TurnCall's call-init asks for the agent."""

    server_url: str
    secret: str | None = field(default=None, repr=False)
    mode: str = "cascade"


NONNA_AGENT_ID = os.environ.get(
    "NONNA_AGENT_ID", "54c1947d-b128-48e3-8055-25407987960b"
)


class _QuietServer(uvicorn.Server):
    """uvicorn without its signal handlers, which would take pytest's."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


async def nonna_as_s2s(stack: Stack, agent_id: str) -> dict:
    """Nonna's stored config as an inline S2S agent: her prompt, greeting, tools,
    room and menu KB, on her `s2s` block (OpenAI Realtime). Her MCP server is
    left out: it has no working credential without the builder (builder-api#142)
    and its tools have side effects."""
    async with httpx.AsyncClient(
        base_url=stack.api, headers={"Authorization": f"Bearer {stack.api_key}"}
    ) as api:
        agent = await api.get(f"/v1/agents/{agent_id}")
        links = await api.get(f"/v1/agents/{agent_id}/knowledge-bases")
    agent.raise_for_status()
    links.raise_for_status()
    kb_fields = (
        "knowledge_base_id",
        "mode",
        "top_k",
        "similarity_threshold",
        "tool_description",
    )
    return {
        **agent.json()["data"]["config"],
        "pipeline_mode": "s2s",
        "mcp_servers": [],
        "knowledge_bases": [
            {k: link[k] for k in kb_fields} for link in links.json()["data"]
        ],
    }


@asynccontextmanager
async def s2s_call_init(
    stack: Stack, agent_id: str = NONNA_AGENT_ID
) -> AsyncIterator[Route]:
    """A call-init server on loopback answering with Nonna as an S2S agent.
    TurnCall, in docker, reaches it through host.docker.internal."""
    body = json.dumps({"agent": await nonna_as_s2s(stack, agent_id)}).encode()

    async def app(scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = _QuietServer(
        uvicorn.Config(app, lifespan="off", log_level="warning", access_log=False)
    )
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if serving.done():
                serving.result()
            await asyncio.sleep(0.01)
        port = sock.getsockname()[1]
        yield Route(f"http://host.docker.internal:{port}/call-init", mode="s2s")
    finally:
        server.should_exit = True
        await serving
        sock.close()


@pytest.fixture(params=["cascade", "s2s"])
async def route(request, stack: Stack) -> AsyncIterator[Route]:
    """Cascade: the builder backend's call-init, as the Test tab calls her.
    S2S: the same agent as an S2S inline config, from our own call-init."""
    if request.param == "cascade":
        yield Route(stack.call_init, stack.call_init_secret)
        return
    async with s2s_call_init(stack) as s2s:
        yield s2s


@asynccontextmanager
async def nonna_call(stack: Stack, route: Route, lines: list[str]):
    """Dial Nonna and hear her greeting. Every caller line is synthesized before
    dialling: a slow /speak mid-call left the caller silent long enough for her
    idle check-in."""
    from aiortc import RTCPeerConnection, RTCSessionDescription

    pc = RTCPeerConnection()
    mic, ear = Mic(), Ear()
    listening: list[asyncio.Task] = []
    pc.on(
        "track", lambda track: listening.append(asyncio.create_task(ear.listen(track)))
    )
    pc.addTrack(mic.track)
    api = httpx.AsyncClient(
        base_url=stack.api,
        headers={"Authorization": f"Bearer {stack.api_key}"},
        timeout=60,
    )
    deepgram = httpx.AsyncClient()
    try:
        audio = await asyncio.gather(
            *(speak(deepgram, stack.deepgram, line) for line in lines)
        )
        await pc.setLocalDescription(await pc.createOffer())
        connected = time.monotonic()
        answer = await api.post(
            "/v1/webrtc/connect",
            json={
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "requestData": {
                    "server_url": route.server_url,
                    "server_url_secret": route.secret,
                },
            },
        )
        assert answer.status_code == 200, answer.text
        call = Call(api, answer.json()["call_id"])
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer.json()["sdp"], type="answer")
        )

        # The greeting, as it reached the caller's ear.
        await call.says(("nonna",))
        await ear.until_spoken(since=connected)
        heard = await transcribe(deepgram, stack.deepgram, bytes(ear.pcm))
        assert "nonna" in heard.lower(), f"greeting heard as {heard!r}"

        yield Conversation(call, ear, mic, dict(zip(lines, audio, strict=True)))
    finally:
        await pc.close()
        for task in listening:
            task.cancel()
        await api.aclose()
        await deepgram.aclose()


def assert_she_hung_up(ended: dict, tools: list[str], allowed: set[str]) -> None:
    assert ended["ended_reason"] == "assistant_ended_call", ended
    assert ended["latency_summary"] is not None
    assert tools[-1:] == ["end_call"], tools
    assert set(tools) <= allowed | {"end_call"}, tools


HOURS = "Hi, what are your opening hours?"
GOODBYE = "That's all, thank you. Goodbye!"


async def test_she_answers_the_opening_hours(stack: Stack, route: Route) -> None:
    async with nonna_call(stack, route, [HOURS, GOODBYE]) as talk:
        await talk.ask(HOURS, ("tuesday", "six", "6"))
        ended, tools = await talk.hang_up_with(GOODBYE)

    # Searching the menu KB is allowed (its hint says search before saying no);
    # anything else, the calendar above all, has side effects hours never need.
    assert_she_hung_up(ended, tools, allowed={"query_knowledge"})


MENU = "What do you have on the menu?"
SUSHI = "Do you have sushi?"
DISHES = ("soup", "salad", "roll", "sushi", "salmon", "tuna", "pasta", "dessert")


async def test_she_reads_the_menu_from_her_knowledge_base(
    stack: Stack, route: Route
) -> None:
    async with nonna_call(stack, route, [MENU, SUSHI, GOODBYE]) as talk:
        await talk.ask(MENU, DISHES)
        sushi = await talk.ask(SUSHI, ("sushi", "roll", "nigiri", "sashimi"))
        ended, tools = await talk.hang_up_with(GOODBYE)

    # The menu (Simaki) is in a tool-mode KB: only a search can know it. Both
    # live calls that found #286/#287 said "no sushi" with it a search away.
    assert "query_knowledge" in tools, tools
    assert not any(no in sushi for no in ("don't", "do not", "no sushi")), sushi
    assert_she_hung_up(ended, tools, allowed={"query_knowledge"})


# Her prompt's order: party size, date, time, name, phone, allergies, then a
# read-back. Each step names the words her next question should hold, so an
# answer out of order fails with the reply she gave.
BOOKING = [
    ("I'd like to book a table, please.", ("how many", "people", "guests", "party")),
    ("Four people.", ("date", "day", "when")),
    ("This Friday.", ("time", "what time", "when")),
    ("Eight in the evening.", ("name",)),
    # Her STT spelled "Rossi" as "Rossy": a name it spells one way.
    ("Smith.", ("phone", "number")),
    ("Zero five four, one two three, four five six seven.", ("allerg", "dietary")),
]
NO_ALLERGIES = "No allergies."
NOT_YET = "Actually, let me check with my wife first and call back. Goodbye!"


@pytest.mark.skip(reason="disabled on request; ~2 min per run")
async def test_she_takes_a_reservation_up_to_the_read_back(
    stack: Stack, route: Route
) -> None:
    lines = [line for line, _ in BOOKING] + [NO_ALLERGIES, NOT_YET]
    async with nonna_call(stack, route, lines) as talk:
        for line, next_question in BOOKING:
            await talk.ask(line, next_question)
        read_back = await talk.ask(NO_ALLERGIES, ("confirm", "correct", "right"))
        # Never confirmed: her prompt books a real calendar event on a yes, and
        # its tools hold no delete. Stopping here leaves nothing behind.
        ended, tools = await talk.hang_up_with(NOT_YET)

    for detail in (("four", "4"), ("friday",), ("eight", "8"), ("smith",)):
        assert any(word in read_back for word in detail), (detail, read_back)
    assert_she_hung_up(ended, tools, allowed={"query_knowledge"})
