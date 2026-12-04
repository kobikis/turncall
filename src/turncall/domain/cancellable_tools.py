"""Cancellable async tools (#504): the rule and the cancel tools' names.

An async tool marked `cancellable` gets a `cancel_<name>` tool while it runs
(pipecat's `cancellable_by_llm`), so the model can drop a lookup the caller no
longer wants. Only an async tool can be cancelled: a sync one holds the model
until it returns, so there is never a moment it could ask. One rule for the
API's schema and agent acceptance, so a call-init inline agent is refused with
the same words a save is.

No pipecat here: `CANCEL_TOOL_PREFIX` is pipecat's own spelling, which
`tests/unit/test_cancellable_tools.py` pins against `cancel_tool_name`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from turncall.domain.enums import ToolExecutionMode

CANCEL_TOOL_PREFIX = "cancel_"

CANCELLABLE_NEEDS_ASYNC = (
    "cancellable needs execution_mode 'async': a sync tool holds the model "
    "until it returns, so there is never a moment to cancel it"
)


class _Tool(Protocol):
    name: str
    execution_mode: ToolExecutionMode
    cancellable: bool


def cancellable_refusal(
    *, cancellable: bool, execution_mode: ToolExecutionMode
) -> str | None:
    """Why a tool's `cancellable` cannot hold, or None."""
    if cancellable and execution_mode != ToolExecutionMode.ASYNC:
        return CANCELLABLE_NEEDS_ASYNC
    return None


def cancel_tool_names(tools: Iterable[_Tool]) -> frozenset[str]:
    """The cancel tools a call with these tools offers: one per cancellable
    async tool, except where a tool of its own already has the name (pipecat
    leaves the name to it and offers no cancel tool, with a warning)."""
    tools = list(tools)
    taken = {t.name for t in tools}
    wanted = {
        f"{CANCEL_TOOL_PREFIX}{t.name}"
        for t in tools
        if t.cancellable and t.execution_mode == ToolExecutionMode.ASYNC
    }
    return frozenset(wanted - taken)
