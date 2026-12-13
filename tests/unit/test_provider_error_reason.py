"""`error.raised` keeps the provider's reason and names the provider (#520).

pipecat can give up on a provider in its own words, with the provider's on
the frame's exception: Gemini Live, its connection refused three times, says
"Max consecutive failures (3) reached" and nothing of the model it could not
find. A real Gemini Live service, a real pipeline, a socket Gemini closes.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from pipecat.frames.frames import ErrorFrame

from tests.unit.test_call_session import _make_call_session

# What Gemini closed the session with when an agent named another provider's
# model (2026-11-26, local stack).
_CLOSE_REASON = (
    "models/eleven_realtime_v1_max is not found for API version v1beta, "
    "or is not supported for bidiGenerateContent."
)


class _ClosingSocket:
    """Gemini's socket as the server closes it at setup: 1008, a reason."""

    attempts = 0

    async def __aenter__(self) -> "_ClosingSocket":
        type(self).attempts += 1
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def send(self, _message: object) -> None:
        return None

    async def recv(self, *_args: object, **_kwargs: object) -> bytes:
        from websockets.exceptions import ConnectionClosedError
        from websockets.frames import Close

        raise ConnectionClosedError(Close(1008, _CLOSE_REASON), None)


def _gemini_live():
    from turncall.domain.models import AgentConfig, S2SConfig
    from turncall.orchestrator.s2s_config import create_s2s_service
    from turncall.services.credentials import Credentials

    config = AgentConfig(
        pipeline_mode="s2s",
        s2s=S2SConfig(provider="google", model="eleven_realtime_v1_max"),
    )
    return create_s2s_service(config, Credentials(platform={"google": "k"}))


async def _run_until_it_gives_up(service, call) -> None:
    """The service in a pipeline, its errors handled as a call's are."""
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import (
        PipelineWorker,
        ProcessorUnusablePolicy,
    )
    from pipecat.workers.runner import WorkerRunner

    from turncall.orchestrator.call_session import run_until_pipeline_done

    worker = PipelineWorker(
        Pipeline([service]),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    @worker.event_handler("on_pipeline_error")
    async def _record(_worker: object, frame: ErrorFrame) -> None:
        await call._on_pipeline_error(frame)

    runner = WorkerRunner(handle_sigint=False)
    await asyncio.wait_for(run_until_pipeline_done(runner, worker), timeout=15)


@pytest.mark.unit
async def test_gemini_live_giving_up_says_why_and_names_google() -> None:
    _ClosingSocket.attempts = 0
    call = _make_call_session(uuid4())
    service = _gemini_live()
    with (
        patch("google.genai.live.ws_connect", lambda *_a, **_k: _ClosingSocket()),
        patch.object(call, "_log_event", AsyncMock()) as log_event,
    ):
        await _run_until_it_gives_up(service, call)

    assert _ClosingSocket.attempts == 3
    log_event.assert_awaited_once()
    event_type, payload = log_event.await_args.args
    assert event_type == "error.raised"
    assert payload["provider"] == "google"
    assert payload["stage"].startswith("HandoffGeminiLive")
    assert payload["error"].startswith("Max consecutive failures (3) reached")
    assert _CLOSE_REASON in payload["error"]
    assert call.pipeline_errors == [f"{payload['stage']}: {payload['error']}"]


def _frame(error: str, exception: Exception | None) -> SimpleNamespace:
    vendor = type(
        "DeepgramTTSService",
        (),
        {"__module__": "pipecat.services.deepgram.tts", "is_usable": False},
    )
    return SimpleNamespace(
        error=error, exception=exception, fatal=False, processor=vendor(), category=None
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "exception"),
    [
        ("Unknown voice: aura-2-nobody-en", None),
        # The usual shape: pipecat already put the exception in its message.
        (
            "Error: Unknown voice: aura-2-nobody-en",
            ValueError("Unknown voice: aura-2-nobody-en"),
        ),
    ],
)
async def test_a_message_that_already_says_it_is_kept_as_is(
    error: str, exception: Exception | None
) -> None:
    call = _make_call_session(uuid4())
    with patch.object(call, "_log_event", AsyncMock()) as log_event:
        await call._on_pipeline_error(_frame(error, exception))
    payload = log_event.await_args.args[1]
    assert payload["error"] == error
    assert payload["provider"] == "deepgram"


@pytest.mark.unit
async def test_a_processor_that_is_no_provider_names_none() -> None:
    call = _make_call_session(uuid4())
    frame = SimpleNamespace(
        error="Output write timed out",
        exception=None,
        fatal=True,
        processor=SimpleNamespace(is_usable=False),
        category=None,
    )
    with patch.object(call, "_log_event", AsyncMock()) as log_event:
        await call._on_pipeline_error(frame)
    assert "provider" not in log_event.await_args.args[1]
