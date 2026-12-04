"""Wait reassurance (#505), over the running app.

While the caller waits on an async tool, the agent is asked — after
`wait_reassurance.interval_secs` of quiet — whether to reassure them: it says
one short line in its own words, or answers with the silent mark and says
nothing. User waiting is never a strike toward `customer_silent`, and the
idle guard does not nudge while the tool runs, however short the user idle
timeout. Seam A: the real app, stub providers, a fake carrier, and a
customer's server whose tool answers slowly.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from aiohttp import web
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.errors import ErrorCategory

from tests.harness import HARNESS_AGENT, Given, Script, ToolCall, run_app
from tests.harness.stubs import StubLLM
from tests.harness.twilio import place_inbound_call
from tests.integration.test_harness_call_procedures import _until
from turncall.orchestrator import pipeline_factory

pytestmark = pytest.mark.integration

ASKED = "Where is my order?"
CHECKING = "Let me check."
REASSURANCE = "Still pulling that up."
ANSWER = "Your order has shipped."
NUDGE = "Are you still there?"
WAITING = "The user is waiting on background work"
SILENT_MARK = "∅"
# Longer than the user idle timeout twice over: without the hold, the idle
# guard would nudge and then hang up while the tool still runs.
TOOL_SECONDS = 5.0


class SlowBackend:
    """The customer's server: `order_status` answers after `TOOL_SECONDS`."""

    def __init__(self) -> None:
        self.url = ""
        self._runner: web.AppRunner | None = None

    async def __aenter__(self) -> SlowBackend:
        app = web.Application()
        app.router.add_post("/order_status", self._answer)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _answer(self, _request: web.Request) -> web.Response:
        await asyncio.sleep(TOOL_SECONDS)
        return web.json_response({"status": "shipped"})


class Model:
    """Answers from what it was given: the caller's question with a line and
    the async tool, the first wait with a reassurance and every later one
    with the silent mark, the tool's result with the answer."""

    def __init__(self) -> None:
        self.given: list[Given] = []
        self.waits = 0

    def __call__(self, given: Given) -> Any:
        self.given.append(given)
        last = given[-1]
        content = str(last.get("content"))
        if last["role"] == "developer" and content.startswith(WAITING):
            self.waits += 1
            return REASSURANCE if self.waits == 1 else SILENT_MARK
        if "shipped" in content:
            return ANSWER
        if last == {"role": "user", "content": ASKED}:
            return (CHECKING, ToolCall("order_status", {}))
        # The tool's "still running" placeholder, should it be answered.
        return SILENT_MARK


def _agent(backend: SlowBackend, *, reassures: bool, **extra: Any) -> dict[str, Any]:
    return {
        **HARNESS_AGENT,
        **extra,
        "first_message": "Hello.",
        "user_idle_timeout_ms": 2000,
        "idle_message": NUDGE,
        "wait_reassurance": {"enabled": reassures, "interval_secs": 1.0},
        "tools": [
            {
                "name": "order_status",
                "description": "Look up the caller's order",
                "parameters_schema": {"type": "object", "properties": {}},
                "execution_mode": "async",
                "webhook_url": f"{backend.url}/order_status",
                "timeout_seconds": 15,
            }
        ],
    }


async def _call(
    monkeypatch: Any,
    model: Model,
    *,
    reassures: bool,
    create_llm: Callable[..., Any] | None = None,
    **agent_extra: Any,
) -> dict[str, Any]:
    """One call: the caller asks, then stays quiet through the slow tool, its
    answer and the idle nudge after it. Returns `call.ended`, after checking
    the call recorded no `call.customer_silent`. `create_llm` replaces the
    harness's LLM factory."""
    script = Script(caller=(ASKED,), agent=(model,) * 20)
    async with (
        SlowBackend() as backend,
        run_app(
            script, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        if create_llm is not None:
            monkeypatch.setattr(pipeline_factory, "_create_llm_service", create_llm)
        agent = _agent(backend, reassures=reassures, **agent_extra)
        number = await app.bind_number(await app.create_agent(agent))
        call = await place_inbound_call(
            app.carrier, app.api, from_number="+15550001234", to_number=number
        )
        await call.wait_for_agent_speech(1)  # the greeting
        await call.say(400)
        await _until(
            lambda: any("shipped" in str(g[-1].get("content")) for g in model.given),
            timeout=TOOL_SECONDS + 10,
        )
        # The answer, then one user idle timeout: the nudge, and not yet the
        # second silence that would end the call.
        await asyncio.sleep(3.2)
        silent = (
            await app.api.get(
                f"/v1/calls/{call.call_id}/events",
                params={"event_type": "call.customer_silent"},
            )
        ).json()["data"]
        await call.hang_up()
        ended = await app.sink.wait_for("call.ended")
    assert silent == []
    assert ended["payload"]["ended_reason"] != "customer_silent"
    return ended


def _spoken(ended: dict[str, Any]) -> list[str]:
    return [line["text"] for line in ended["payload"]["transcript"]]


async def test_the_agent_reassures_a_waiting_caller_in_its_own_words(monkeypatch):
    model = Model()
    ended = await _call(monkeypatch, model, reassures=True)

    # Told once how to answer a wait, then asked once per interval of quiet:
    # a reassurance, then the silent mark, until the tool answered.
    system = model.given[0][0]
    assert system["role"] == "system" and SILENT_MARK in system["content"]
    assert model.waits >= 2
    spoken = _spoken(ended)
    assert spoken.count(REASSURANCE) == 1, spoken
    assert not any(SILENT_MARK in text for text in spoken), spoken
    # No nudge while the caller waited; the idle guard was armed all along,
    # and nudged only once the answer left the caller with the turn.
    assert spoken.count(NUDGE) == 1, spoken
    assert spoken.index(REASSURANCE) < spoken.index(ANSWER) < spoken.index(NUDGE)


async def test_a_waiting_caller_is_never_nudged_or_hung_up_on(monkeypatch):
    """Off, the wait is silence: still no strike toward `customer_silent`."""
    model = Model()
    ended = await _call(monkeypatch, model, reassures=False)

    assert model.waits == 0
    system = model.given[0][0]
    assert SILENT_MARK not in system["content"]
    spoken = _spoken(ended)
    assert REASSURANCE not in spoken, spoken
    assert spoken.count(NUDGE) == 1, spoken
    assert spoken.index(CHECKING) < spoken.index(ANSWER) < spoken.index(NUDGE)


class _RefusingLLM(StubLLM):
    """A primary whose key the provider refuses: every turn is unusable."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        await self.push_error("401 invalid key", category=ErrorCategory.AUTHENTICATION)


async def test_a_backup_llm_reassures_as_the_primary_would(monkeypatch):
    model = Model()
    backup = {"provider": "openai", "model": "gpt-4.1-mini"}

    def create_llm(config: Any, *_a: Any, system_instruction: str = "", **_k: Any):
        if config.llm.model == backup["model"]:
            return StubLLM((model,) * 20, system_instruction)
        return _RefusingLLM((), system_instruction)

    ended = await _call(
        monkeypatch,
        model,
        reassures=True,
        create_llm=create_llm,
        llm={"failover": [backup]},
    )

    assert [f["to"] for f in ended["payload"]["failovers"]] == ["openai/gpt-4.1-mini"]
    assert model.waits >= 2
    assert SILENT_MARK in model.given[0][0]["content"]
    spoken = _spoken(ended)
    assert spoken.count(REASSURANCE) == 1, spoken
    assert not any(SILENT_MARK in text for text in spoken), spoken
