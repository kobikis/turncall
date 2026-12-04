"""GPT-Live reassures a caller waiting on a slow delegate (#506).

The agent's tool is slow — a local webhook answering after `_TOOL_SECS`, run
`live` — so the delegate waits on it past `interval_secs` several times. Each
time, the delegate decides (pipecat's wait-reassurance prompt, on the
delegate's own model): one line, which gpt-live-1 voices, or silence. What
the delegate decided is recorded at the live service; what the caller heard
is the audio-mode `response` events, as in the idle check-in test.

Run on both `openai_live` models (`tests/gpt_live_models.py`): the default,
gpt-live-1.1 (#500), and gpt-live-1, which an agent that names it keeps.

Live: needs OPENAI_API_KEY (GPT-Live, and the delegate's default model).
Skipped without it.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any
from uuid import uuid4

import pytest
from aiohttp import web
from tests.accepted import accepted
from tests.gpt_live_models import GPT_LIVE_MODELS, openai_live_s2s

from turncall.config.settings import Settings
from turncall.domain.enums import EvalKind, EvalModality
from turncall.evals import scenario as scenario_mod
from turncall.evals.harness import run_iteration
from turncall.evals.runner import ResolvedTarget
from turncall.orchestrator.delegation_events import DelegationTrackingLiveService
from turncall.services.tool_mocks import ToolMocks

pytestmark = [pytest.mark.live, pytest.mark.asyncio]

_TOOL_SECS = 14.0
_REPLY = {"expect": [{"event": "response", "within_ms": 30000}]}
# Each reassurance is a `response` too, so the wait for the answer gets a slot
# per possible reassurance: `_TOOL_SECS` over the interval, and spare. A slot
# left over fails on its timeout and stops the script (pipecat's
# `stop_on_failure`), so a passing run waits out one, kept short: a
# reassurance follows a quiet `interval_secs`.
_WAITING = {"expect": [{"event": "response", "within_ms": 15000}]}
_WAITING_SLOTS = 8


class _SlowAvailability:
    """The tool's webhook: tables at eight, after `_TOOL_SECS`."""

    def __init__(self) -> None:
        self.url = ""
        self._runner: web.AppRunner | None = None

    async def __aenter__(self) -> _SlowAvailability:
        app = web.Application()
        app.router.add_post("/availability", self._answer)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://127.0.0.1:{port}/availability"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _answer(self, _request: web.Request) -> web.Response:
        await asyncio.sleep(_TOOL_SECS)
        return web.json_response({"available": ["20:00"]})


@pytest.fixture(autouse=True)
async def _close_shared_clients() -> Any:
    """The tool's webhook goes out on the process's shared HTTP client, bound
    to the loop that made it; each parametrized run has a loop of its own."""
    yield
    from turncall.adapters.aiohttp_client import close_aiohttp_session
    from turncall.adapters.http_client import close_http_client

    await close_http_client()
    await close_aiohttp_session()


@pytest.fixture
def session_factory() -> Any:
    from turncall.storage.database import create_engine, create_session_factory

    return create_session_factory(create_engine(Settings().database))


def _asks(reply: str) -> bool:
    return re.search(r"you (still )?there", reply.lower()) is not None


@GPT_LIVE_MODELS
async def test_a_caller_waiting_on_a_slow_delegate_hears_a_reassurance(
    openai_key: str,
    session_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    built_live_models: list[str],
    live_model: str | None,
    expected_model: str,
) -> None:
    decided: list[str | None] = []
    relay = DelegationTrackingLiveService.relay_reassurance

    async def _recorded(self: Any, line: str | None) -> None:
        decided.append(line)
        await relay(self, line)

    monkeypatch.setattr(DelegationTrackingLiveService, "relay_reassurance", _recorded)

    async with _SlowAvailability() as tool:
        blob = {
            "pipeline_mode": "s2s",
            "system_prompt": "You are the receptionist at Luigi's restaurant.",
            "first_message": "Thanks for calling Luigi's, how can I help?",
            "user_idle_timeout_ms": 4000,
            "s2s": openai_live_s2s(live_model),
            "wait_reassurance": {"enabled": True, "interval_secs": 3},
            "tools": [
                {
                    "name": "check_availability",
                    "description": "Check which tables are free tonight.",
                    "parameters_schema": {"type": "object", "properties": {}},
                    "webhook_url": tool.url,
                    # Past `_TOOL_SECS`: the default 10 s timed the lookup
                    # out, and the delegate retried it until the delegation
                    # itself timed out, never answering.
                    "timeout_seconds": 30,
                }
            ],
        }
        turns = [
            _REPLY,
            {"user": "Hi, do you have a table for two tonight?", **_REPLY},
            *[_WAITING] * _WAITING_SLOTS,
        ]
        parsed = scenario_mod.parse(
            scenario_mod.with_modality({"turns": turns}, EvalModality.AUDIO),
            name="live-openai-live-wait-reassurance",
        )
        result = await run_iteration(
            parsed=parsed,
            kind=EvalKind.SCRIPTED,
            target=ResolvedTarget(
                project_id=uuid4(),
                agent=accepted(blob),
                config_blob=blob,
                agent_id=None,
            ),
            modality=EvalModality.AUDIO,
            settings=Settings(),
            session_factory=session_factory,
            run_id=uuid4(),
            tool_mocks=ToolMocks(live=True),
        )

    assert set(built_live_models) == {expected_model}, built_live_models
    replies = [e["text"] for e in result.events_seen if e["type"] == "response"]
    answer = next(
        # "8", "8pm", "8:00" or "eight"; not "28".
        (i for i, r in enumerate(replies) if re.search(r"\b8(?!\d)|eight", r.lower())),
        None,
    )
    assert answer is not None, replies
    # The delegate was asked while it waited, and chose a line at least once.
    assert any(decided), decided
    # Waiting, never idle: no "are you still there?" before the answer.
    assert not any(_asks(r) for r in replies[:answer]), replies
