"""Wait reassurance (#505): what the agent may say while the caller waits.

**User waiting** is the silence after the agent's turn while work the caller
is waiting on still runs — an async tool, which pipecat announces as
background work. After `wait_reassurance.interval_secs` of it, pipecat's
wait-reassurance LLM extension asks the model, with a developer message,
whether to reassure the caller: it says one short line in its own words, or
answers with the silent mark, which is dropped unspoken and reported as an
`LLMMarkerResponseFrame` of kind `silent` (what an eval's `llm_marker` with
`marker: silent` asserts). Pipecat's own interval default, instruction and
prompt; TurnCall sets only whether and how often.

Never a strike toward `customer_silent`: pipecat times user waiting on its
own timer, and the idle guard (`CallSession._arm_idle_guard`) counts only
`on_user_turn_idle`, which does not fire while background work runs.

The extension reads a text LLM's reply for the mark, so it belongs on an
`llm` the call builds: cascade's, and gpt-live-1's client delegate (#506).
`refusal` is the one rule for every other S2S agent, applied by agent
acceptance and by the API schema in the same words. Imports no pipecat at
module level, so API validation loads none.
"""

from __future__ import annotations

from typing import Any, Protocol

from turncall.domain.models import resolve_delegation

S2S_REFUSAL = (
    "wait_reassurance is not supported in S2S pipeline mode outside an "
    "openai_live client delegate: a realtime model's reply is audio, which "
    "carries no text to read its choice to stay silent from"
)


class _Config(Protocol):
    """What `refusal` reads: the API's agent schema and the domain's AgentConfig."""

    @property
    def pipeline_mode(self) -> str: ...

    @property
    def s2s(self) -> Any: ...

    @property
    def wait_reassurance(self) -> Any: ...


def refusal(config: _Config, *, has_tools: bool) -> str | None:
    """Why `wait_reassurance` cannot run on this agent, or None.

    `has_tools` decides whether gpt-live-1 gets a client delegate (#244), as
    the caller predicts it (agent acceptance and the schema each have theirs).
    """
    if not config.wait_reassurance.enabled or config.pipeline_mode != "s2s":
        return None
    delegation = resolve_delegation(config.s2s, has_tools=has_tools)
    if delegation is not None and delegation.mode == "client":
        return None
    return S2S_REFUSAL


def with_wait_reassurance(llm: Any, settings: Any) -> Any:
    """`llm` with pipecat's wait-reassurance extension, when `settings` (the
    agent's `wait_reassurance`) enable it; `llm` either way.

    A failover group's every member gets its own (an extension belongs to one
    service), so a backup the call moves to reassures as the primary did.
    Before the pipeline starts: pipecat takes an extension only before setup.
    """
    if not settings.enabled:
        return llm
    from pipecat.turns.wait_reassurance.llm_extension import (
        WaitReassuranceLLMExtension,
    )

    for member in getattr(llm, "llms", None) or [llm]:
        member.add_extension(
            WaitReassuranceLLMExtension(interval_secs=settings.interval_secs)
        )
    return llm
