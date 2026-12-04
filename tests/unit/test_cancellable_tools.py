"""Cancellable async tools (#504): the rule, the eval's view, and the pipecat
hooks the call path leans on.

What a call does with one — the model cancelling a running lookup, both
invocations recorded — is `tests/integration/test_harness_call_cancellable_tool.py`.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from tests.acceptance_support import accepted, refused
from turncall.api.v1.schemas.agents import ToolDefinitionSchema
from turncall.domain.cancellable_tools import (
    CANCEL_TOOL_PREFIX,
    CANCELLABLE_NEEDS_ASYNC,
    cancel_tool_names,
)
from turncall.domain.models import AgentConfig, ToolDefinition
from turncall.evals.run_warnings import warn_never_mocked, warn_unmatched_mocks
from turncall.orchestrator.tool_cancels import stopped_is_recorded
from turncall.services.chat_tools import build_chat_tools

pytestmark = pytest.mark.unit


def _tool(name: str = "check_stock", **over: Any) -> dict[str, Any]:
    return {
        "name": name,
        "description": "Check the stock",
        "parameters_schema": {"type": "object", "properties": {}},
        "webhook_url": "https://crm.test/hook",
        **over,
    }


# --- the rule: async only ------------------------------------------------------


def test_cancellable_is_off_by_default() -> None:
    assert ToolDefinitionSchema(**_tool()).cancellable is False
    assert ToolDefinition(**_tool()).cancellable is False


def test_an_async_tool_may_be_cancellable() -> None:
    tool = ToolDefinitionSchema(**_tool(execution_mode="async", cancellable=True))
    assert tool.cancellable is True


@pytest.mark.parametrize("mode", [{}, {"execution_mode": "sync"}])
def test_a_sync_tool_cannot_be_cancellable(mode: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="cancellable needs execution_mode"):
        ToolDefinitionSchema(**_tool(cancellable=True, **mode))


async def test_an_inline_agent_with_a_cancellable_sync_tool_is_refused() -> None:
    """Call-init's inline agent never passes the API's schema: acceptance
    applies the same rule, with the same words."""
    refusal = await refused({"tools": [_tool("a"), _tool("b", cancellable=True)]})

    assert (refusal.field, refusal.reason) == ("tools[1]", CANCELLABLE_NEEDS_ASYNC)


async def test_an_inline_agent_with_a_cancellable_async_tool_is_accepted() -> None:
    await accepted({"tools": [_tool(execution_mode="async", cancellable=True)]})


# --- the cancel tools a call offers ----------------------------------------------


def _defs(*tools: dict[str, Any]) -> list[ToolDefinition]:
    return [ToolDefinition(**t) for t in tools]


def test_each_cancellable_async_tool_brings_its_cancel_tool() -> None:
    names = cancel_tool_names(
        _defs(
            _tool("check_stock", execution_mode="async", cancellable=True),
            _tool("book", execution_mode="async"),
            _tool("quote"),
        )
    )
    assert names == {"cancel_check_stock"}


def test_a_tool_of_its_own_keeps_the_cancel_name() -> None:
    """pipecat leaves the name to the agent's tool and offers no cancel tool."""
    names = cancel_tool_names(
        _defs(
            _tool("order", execution_mode="async", cancellable=True),
            _tool("cancel_order"),
        )
    )
    assert names == frozenset()


def test_the_prefix_is_pipecats() -> None:
    from pipecat.utils.async_tool_cancellation import cancel_tool_name

    assert cancel_tool_name("check_stock") == f"{CANCEL_TOOL_PREFIX}check_stock"


# --- in an eval: never mocked ---------------------------------------------------


def test_a_mock_for_a_cancel_tool_is_ignored_and_said_so() -> None:
    [warning] = warn_never_mocked(
        {"cancel_check_stock": {}, "check_stock": {}},
        cancel_tools={"cancel_check_stock"},
    )
    assert warning["code"] == "mock_ignored"
    assert warning["tools"] == ["cancel_check_stock"]
    assert "cancel_check_stock stops a running check_stock call" in (warning["message"])


def test_a_tool_of_its_own_named_cancel_is_mockable() -> None:
    """Only the cancel tools the agent's cancellable tools bring are never
    mocked: an agent's own `cancel_booking` webhook is a tool like any other."""
    assert warn_never_mocked({"cancel_booking": {}}, cancel_tools=()) == []


def test_a_mock_for_a_cancel_tool_is_not_also_unmatched() -> None:
    from tests.accepted import accepted as accepted_config
    from turncall.evals.targets import ResolvedTarget

    target = ResolvedTarget(
        project_id=uuid4(),
        agent=accepted_config(
            AgentConfig(
                tools=_defs(
                    _tool("check_stock", execution_mode="async", cancellable=True)
                )
            )
        ),
        config_blob={},
        agent_id=uuid4(),
    )
    warnings = warn_unmatched_mocks(
        {"cancel_check_stock": {}},
        target,
        run_id=uuid4(),
        skill_tools={"cancel_check_stock"},
    )
    assert warnings == []


# --- on text: ignored --------------------------------------------------------------


async def test_a_text_turn_offers_no_cancel_tool() -> None:
    """A text turn is request/response: the tool's result is in before the
    reply, so there is nothing running to cancel."""
    config = AgentConfig(
        tools=_defs(_tool("check_stock", execution_mode="async", cancellable=True))
    )
    tools = await build_chat_tools(config, session_id=uuid4(), project_id=uuid4())

    assert [s["name"] for s in tools.schemas] == ["check_stock"]
    await tools.aclose()


# --- the pipecat hook `record_cancels` wraps ----------------------------------------


def test_pipecats_cancel_tools_are_built_with_the_instances_cancel_handler() -> None:
    """`tool_cancels.record_cancels` replaces `_cancel` on the extension
    instance: pipecat must still read it each time it builds the cancel
    tools. Fails when pipecat renames or rebinds it."""
    from pipecat.services.async_tool_llm_extension import AsyncToolLLMExtension
    from pipecat.services.llm_service import FunctionCallRegistryItem

    async def ours(_params: Any) -> None:
        return None

    async def handler(_params: Any) -> None:
        return None

    extension = AsyncToolLLMExtension()
    assert callable(extension._cancel)
    extension._cancel = ours
    registered = {
        "check_stock": FunctionCallRegistryItem(
            "check_stock",
            handler,
            cancel_on_interruption=False,
            cancellable_by_llm=True,
        )
    }

    [tool] = extension.builtin_tools(registered)

    assert tool.schema.name == "cancel_check_stock"
    assert tool.schema.handler is ours


# --- a call stopped while it ran is recorded `cancelled` --------------------------


async def test_a_tool_stopped_while_it_ran_is_recorded_cancelled(monkeypatch) -> None:
    """Pipecat stops a call by cancelling its handler: the model's cancel, the
    caller talking over a sync tool, the call ending. The row says so, and
    the cancellation still reaches the handler's caller."""
    import asyncio
    from types import SimpleNamespace

    from turncall.domain.enums import ToolExecutionStatus
    from turncall.orchestrator import tool_bridge

    logged: list[tuple[Any, ...]] = []

    async def log(*args: Any, **kwargs: Any) -> None:
        logged.append((*args, kwargs))

    monkeypatch.setattr(tool_bridge, "_log_tool_result", log)
    context = SimpleNamespace(records=True)
    started = asyncio.Event()

    async def lookup() -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    task = asyncio.create_task(
        stopped_is_recorded(
            lookup(),
            tool_bridge._record_stopped(context, "check_stock", {"sku": "A1"}, 0.0),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)  # the record is spawned off the critical path

    [(ctx, name, args, result, _latency, kwargs)] = logged
    assert (ctx, name, args) == (context, "check_stock", {"sku": "A1"})
    assert result == '{"cancelled": true}'
    assert kwargs == {"status": ToolExecutionStatus.CANCELLED}


async def test_an_eval_records_no_stopped_call(monkeypatch) -> None:
    """No `calls` row behind an eval (ADR-0018)."""
    import asyncio
    from types import SimpleNamespace

    from turncall.orchestrator import tool_bridge

    logged: list[Any] = []
    monkeypatch.setattr(
        tool_bridge, "_log_tool_result", lambda *a, **k: logged.append(a)
    )

    async def lookup() -> str:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await stopped_is_recorded(
            lookup(),
            tool_bridge._record_stopped(
                SimpleNamespace(records=False), "check_stock", {}, 0.0
            ),
        )
    assert logged == []
