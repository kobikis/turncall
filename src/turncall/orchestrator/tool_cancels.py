"""Cancellable async tools on a call (#504): what a stopped tool leaves, and
the cancel tools' own record.

Pipecat stops a running tool call by cancelling its handler: the model calling
`cancel_<name>`, the caller talking over a sync tool, the call ending. A
webhook or MCP call stopped that way is recorded `cancelled`; before #504 it
left no row at all. The cancel tools are pipecat's own (`AsyncToolLLMExtension`
registers one per cancellable tool), so their handler is wrapped to record each
cancel as an invocation of its own.

The recording itself is `tool_bridge`'s (`_log_tool_result`, `recorded_tool`),
handed in, so this module needs nothing from it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from turncall.orchestrator.llm_failover import failover_members

# What a stopped call's row and `tool.result` carry: it never answered.
CANCELLED_RESULT = json.dumps({"cancelled": True})

# Set on an extension whose cancel tools `record_cancels` already records.
_RECORDS_CANCELS = "_turncall_records_cancels"


async def stopped_is_recorded(
    work: Awaitable[str], record_stopped: Callable[[], None]
) -> str:
    """Await a tool's work; one stopped while it ran is recorded
    (`record_stopped`) and stopped all the same."""
    try:
        return await work
    except asyncio.CancelledError:
        record_stopped()
        raise


def record_cancels(llm: Any, recorded: Callable[[Any], Any]) -> None:
    """Run every `cancel_<name>` call through `recorded` (a handler → the
    handler recorded), on each failover member's extension, once.

    Pipecat's `AsyncToolLLMExtension` registers the cancel tools with its
    `_cancel` method as the handler, read again each time it builds them. So
    the handler is wrapped on the instance before the first cancellable tool is
    registered. A private method: `tests/unit/test_cancellable_tools.py` fails
    when pipecat moves it.
    """
    from pipecat.services.async_tool_llm_extension import AsyncToolLLMExtension

    for member in failover_members(llm):
        extension = member.get_extension(AsyncToolLLMExtension)
        if extension is None or getattr(extension, _RECORDS_CANCELS, False):
            continue
        extension._cancel = recorded(extension._cancel)
        setattr(extension, _RECORDS_CANCELS, True)
