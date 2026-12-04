"""A cancellable async tool (#504), over the running app.

An async tool marked `cancellable` gives the model `cancel_<name>` while it
runs. The caller asks for a stock check, the tool's webhook is slow, the
caller changes their mind: the model calls the cancel tool, the lookup is
dropped, and the agent answers the caller. Both are in `tool_invocations`:
the lookup `cancelled`, the cancel as its own invocation. A sync tool cannot
be cancellable: saving one is a 422, and a call-init inline agent carrying one
is refused at the carrier, unanswered. Seam A: the real app, stub providers, a
fake carrier, a customer's server answering the tool's webhook.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from aiohttp import web

from tests.harness import HARNESS_AGENT, Given, Script, ToolCall, run_app
from tests.harness.twilio import place_inbound_call
from tests.integration.test_call_init_project_scope import (
    SCRIPT,
    _calls,
    _ring_refused,
    _route,
    _wrap_voice_llm,
    prompts,  # noqa: F401 - a fixture
)
from tests.integration.test_text_session_variables import CallInitServer
from tests.integration.test_voice_call_init_acceptance import (
    warnings,  # noqa: F401 - a fixture
)
from turncall.domain.cancellable_tools import CANCELLABLE_NEEDS_ASYNC

pytestmark = pytest.mark.integration

CALLER = "+15550001234"


class SlowBackend:
    """The customer's server: `/check_stock` holds every request until the
    test ends, as a lookup slower than the conversation does."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.url = ""
        self._release = asyncio.Event()
        self._runner: web.AppRunner | None = None

    async def __aenter__(self) -> SlowBackend:
        app = web.Application()
        app.router.add_post("/check_stock", self._answer)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._release.set()
        if self._runner is not None:
            await self._runner.cleanup()

    async def _answer(self, request: web.Request) -> web.Response:
        self.requests.append(await request.json())
        await self._release.wait()
        return web.json_response({"in_stock": 3})


def _agent(given: list[Given]) -> Callable[[Given], Any]:
    """The model: asked for stock it says so and starts the lookup; told
    never mind, it cancels it; told the cancel worked, it answers."""

    def answer(context: Given) -> Any:
        given.append(context)
        last = context[-1]
        text = str(last.get("content"))
        if last["role"] == "user" and "stock" in text:
            return ("Let me check.", ToolCall("check_stock", {"sku": "A1"}))
        if last["role"] == "user" and "never mind" in text:
            return ToolCall("cancel_check_stock", {})
        if '"cancelled": "' in text:
            return "Okay, I've dropped that lookup."
        return "One moment."

    return answer


async def _until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError("the call never got there")
        await asyncio.sleep(0.05)


async def _invocations(app: Any, call_id: str, count: int) -> list[dict[str, Any]]:
    """The call's tool invocation rows, once `count` are written (recorded
    off the tool's critical path)."""
    rows: list[dict[str, Any]] = []
    for _ in range(100):
        rows = (await app.api.get(f"/v1/tools/invocations/{call_id}")).json()["data"]
        if len(rows) >= count:
            break
        await asyncio.sleep(0.1)
    return rows


def _check_stock(url: str, **over: Any) -> dict[str, Any]:
    return {
        "name": "check_stock",
        "description": "Check the stock of a product",
        "parameters_schema": {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
        },
        "webhook_url": f"{url}/check_stock",
        "timeout_seconds": 60,
        **over,
    }


async def test_the_model_cancels_a_running_lookup_and_the_caller_is_answered(
    monkeypatch,
) -> None:
    given: list[Given] = []
    script = Script(
        caller=("Can you check the stock for A1?", "Actually, never mind."),
        agent=(_agent(given),) * 12,
    )
    async with (
        SlowBackend() as backend,
        run_app(
            script, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        agent_id = await app.create_agent(
            {
                **HARNESS_AGENT,
                "first_message": "Hello.",
                "tools": [
                    _check_stock(backend.url, execution_mode="async", cancellable=True)
                ],
            }
        )
        number = await app.bind_number(agent_id)
        call = await place_inbound_call(
            app.carrier, app.api, from_number=CALLER, to_number=number
        )
        await call.wait_for_agent_speech(1)  # the greeting
        await call.say(400)
        await _until(lambda: len(backend.requests) == 1)  # the lookup is running
        await call.wait_for_agent_speech(2)
        await call.say(400)
        await _until(lambda: any('"cancelled": "' in str(g[-1]) for g in given))
        await call.wait_for_agent_speech(3)
        rows = await _invocations(app, call.call_id, 2)
        await call.hang_up()
        await app.sink.wait_for("call.ended")

    by_name = {r["tool_name"]: r for r in rows}
    # The lookup was stopped, and says so: not a timeout, not a failure.
    assert by_name["check_stock"]["status"] == "cancelled", rows
    assert by_name["check_stock"]["input_json"] == {"sku": "A1"}
    # The model's cancel is an invocation of its own, naming what it stopped.
    cancel = by_name["cancel_check_stock"]
    assert cancel["status"] == "succeeded", rows
    assert cancel["output_json"]["function_name"] == "check_stock"
    assert cancel["output_json"]["cancelled"], cancel
    # The model was taught to cancel, and was answered after it did.
    system = given[0][0]
    assert system["role"] == "system"
    assert "ASYNC TOOL CANCELLATION" in system["content"], system
    answered = given[-1]
    assert any(
        '"cancelled": "stub_call_1"' in m["content"]
        for m in answered
        if m["role"] == "tool"
    ), answered


async def test_a_sync_tool_cannot_be_saved_cancellable(monkeypatch) -> None:
    async with run_app(
        Script(), set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
    ) as app:
        response = await app.api.post(
            "/v1/agents",
            json={
                "name": "sync-cancellable",
                "config": {
                    **HARNESS_AGENT,
                    "tools": [_check_stock("https://crm.test", cancellable=True)],
                },
            },
        )

    assert response.status_code == 422, response.text
    assert "cancellable needs execution_mode 'async'" in response.text


async def test_call_init_refuses_an_inline_agent_with_a_sync_cancellable_tool(
    monkeypatch,
    redis_env,
    prompts,  # noqa: F811 - the imported fixture
    warnings,  # noqa: F811 - the imported fixture
) -> None:
    """Agent acceptance, the same rule as the API's 422 (#504): refused at the
    carrier before the caller is answered, no call row, no LLM built."""
    inline = {
        **HARNESS_AGENT,
        "tools": [_check_stock("https://tools.example.com", cancellable=True)],
    }
    async with (
        CallInitServer({"agent": inline}) as server,
        run_app(
            SCRIPT, set_env=monkeypatch.setenv, set_attr=monkeypatch.setattr
        ) as app,
    ):
        built = _wrap_voice_llm(monkeypatch, prompts)
        number = await _route(app, "twilio", server.url)
        await _ring_refused(app, "twilio", number)
        calls = await _calls(app)

    assert len(server.requests) == 1
    assert calls == []
    assert built == []
    [refused] = [line for line in warnings if "agent_refused" in line]
    assert "origin=call_init" in refused
    assert "field=tools[0]" in refused
    assert CANCELLABLE_NEEDS_ASYNC in refused
