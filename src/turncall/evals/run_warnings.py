"""What the author of a run has to be told, that is not a verdict.

Things a run can only say in the run itself (#96, #119). None of them is
a failure and none is an error: a mock that can never fire (or is never used,
#431), a judge that is not
the one that decided this scenario's last verdict, and a worker older than the
code it is running. They were worker log lines, which is the container's
stdout — and nobody reading a run back has ever seen it.

Each returns a list so a caller can concatenate them without caring which
fired, and each is safe to call on any run.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any
from uuid import UUID

from loguru import logger

from turncall.evals.targets import ResolvedTarget


def warn_unmatched_mocks(
    tool_mocks: dict[str, Any],
    target: ResolvedTarget,
    *,
    run_id: UUID,
    skill_tools: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Say so when a mock names a tool this run can never call.

    An eval builds its pipeline through `build_call_pipeline`, which takes no
    MCP manager, so an agent's MCP servers are neither connected nor
    discovered: nothing is contacted (which is the point), but the model is
    never shown those tools either, and a mock keyed to one sits there meaning
    nothing. A typo in a mock's name looks exactly the same. Silence is the
    worst of the three, since a mock that never fires reads as a tool that was
    never called.

    ponytail: a warning, not a rejection — the agent can be edited after the
    scenario was written, and failing a queued run over a stale mock helps
    nobody. Advertising mocked-but-undiscovered tools to the model is the real
    fix, and needs a schema the mock does not carry today (#74's inline targets
    are the sanctioned way to give an eval a tool surface of its own).

    `skill_tools` are the tools the run's resolved skills bring (#431): the
    model is offered them once it loads the skill, so a mock naming one can
    fire.
    """
    if not tool_mocks:
        return []
    from turncall.domain.models import BUILTIN_TOOL_NAMES
    from turncall.services.retrieval import KNOWLEDGE_TOOL_SCHEMA

    # ponytail: `query_knowledge` counts whether or not the agent has a
    # tool-mode knowledge base — the target carries no KB links, and a mock
    # for a search that is never offered is the rarer mistake.
    known = (
        {t.name for t in target.config.tools}
        | set(BUILTIN_TOOL_NAMES)
        | {KNOWLEDGE_TOOL_SCHEMA["name"]}
        | set(skill_tools)
    )
    unmatched = sorted(set(tool_mocks) - known)
    if not unmatched:
        return []
    servers = len(target.config.mcp_servers)
    logger.warning(
        "eval_mock_matches_no_tool",
        run_id=str(run_id),
        tools=unmatched,
        mcp_servers=servers,
    )
    # Returned as well as logged (#96): the log is the worker's container and
    # the author reads the run. The MCP server count is the valuable half —
    # it is what says "this is the MCP limitation, not your typo".
    return [
        {
            "code": "mock_matches_no_tool",
            "message": (
                f"{len(unmatched)} mock(s) name a tool this run cannot call: "
                + ", ".join(unmatched)
                + (
                    f". The agent has {servers} MCP server(s), whose tools an "
                    "eval never connects or advertises — a mock naming one can "
                    "never fire."
                    if servers
                    else ". Check the tool name against the agent's tools."
                )
            ),
            "tools": unmatched,
            "mcp_servers": servers,
        }
    ]


def warn_never_mocked(
    tool_mocks: dict[str, Any], *, cancel_tools: Collection[str] = ()
) -> list[dict[str, Any]]:
    """Say so when a mock names a tool an eval never mocks (#431, #449, #504).

    `load_skill` and `move_to_step` change the agent under test — a skill's
    instructions and tools join its prompt, a procedure moves to another step
    — and reach nothing outside the eval, so they always run; a canned answer
    for one would test an agent that never gets the skill, or whose moves
    nothing checks. So does a `cancel_<name>` tool (`cancel_tools`, the ones
    the agent's cancellable tools bring): it stops the agent's own call. The
    mock is ignored rather than refused, for the reason a stale mock is only
    warned about: failing a queued run over it helps nobody.
    """
    from turncall.domain.cancellable_tools import CANCEL_TOOL_PREFIX
    from turncall.services.tool_mocks import NEVER_MOCKED

    never = {
        **NEVER_MOCKED,
        **{
            name: f"stops a running {name.removeprefix(CANCEL_TOOL_PREFIX)} call"
            for name in cancel_tools
        },
    }
    ignored = sorted(set(tool_mocks) & never.keys())
    if not ignored:
        return []
    changes = "; ".join(f"{name} {never[name]}" for name in ignored)
    return [
        {
            "code": "mock_ignored",
            "message": (
                f"the mock(s) for {', '.join(ignored)} were ignored: an eval "
                f"always runs them ({changes}), as they change the agent under "
                "test and nothing outside it. Mock the tools they lead to "
                "instead."
            ),
            "tools": ignored,
        }
    ]


def warn_ambience_skipped(target: ResolvedTarget) -> list[dict[str, Any]]:
    """Say so when the agent has ambience, which an eval never plays (ADR-0021).

    Forced off on purpose — in audio mode the judge reads a transcription of the
    agent's own output, and a room under it is variance unrelated to the agent.
    Silent, it reads two wrong ways: as ambience being broken, or, from a passing
    audio run, as ambience being safe on a call it was never part of.
    """
    ambience = target.config.ambience
    if ambience is None:
        return []
    return [
        {
            "code": "ambience_skipped",
            "message": (
                f"the agent's ambience (sound {ambience.sound}) did not play: "
                "evals always run without it, so a verdict never moves because "
                "of audio unrelated to the agent's behaviour."
            ),
            "sound": str(ambience.sound),
        }
    ]


def warn_noise_suppression_skipped(target: ResolvedTarget) -> list[dict[str, Any]]:
    """Say so when the agent has noise suppression on, which an eval never runs
    (#573): the harness's caller audio is synthetic and clean, and filtering it
    would only add variance unrelated to the agent's behaviour."""
    if not target.config.noise_suppression.enabled:
        return []
    return [
        {
            "code": "noise_suppression_skipped",
            "message": (
                "the agent's noise suppression did not run: evals always run "
                "without it, so a verdict never moves because of audio "
                "filtering unrelated to the agent's behaviour."
            ),
        }
    ]


def warn_context_ignored(parsed: Any, target: ResolvedTarget) -> list[dict[str, Any]]:
    """Say so when a scenario's `context:` cannot reach a gpt-live-1 agent.

    gpt-live-1 configures its session from the first context it sees and
    ignores every later one, and that session opens the moment the pipeline is
    ready (#256) — before the harness has even connected, let alone sent the
    scenario's context. It used to land inside the 2s greeting wait, by timing
    rather than design. A simulation has no `context:`.
    """
    config = target.config
    if (
        not getattr(parsed, "context", None)
        or config.pipeline_mode != "s2s"
        or config.s2s.provider != "openai_live"
    ):
        return []
    return [
        {
            "code": "context_ignored",
            "message": (
                "the scenario's `context:` did not reach the agent: an "
                "openai_live session is configured from the agent's own "
                "context when the call starts and never reads a later one. "
                "Put what it sets up in an inline target's system_prompt."
            ),
        }
    ]


_JUDGE_KEYS = (
    "judge_provider",
    "judge_model",
    "judge_temperature",
    "judge_service",
    "judge_factory",
    # The explainer writes the reason a red run is read by, so a reason that
    # changed shape between two runs is the same class of event (#139).
    "explainer_provider",
    "explainer_model",
    "explainer_used",
)

# What the judge read an audio run's replies through (#502): a different STT
# mishears the same reply differently.
_TRANSCRIPTION_KEYS = ("bot_transcription_provider", "bot_transcription")


async def warn_judge_changed(
    session: Any, run: Any, harness: dict[str, Any]
) -> list[dict[str, Any]]:
    """Say so when this scenario's last verdict came from a different judge.

    One indexed query against `scenario_id`, and only for a stored scenario: an
    inline one (#77) has no history to differ from, and neither does the first
    run of anything.
    """
    from turncall.storage.repositories import eval_repo

    if run.scenario_id is None:
        return []
    previous = await eval_repo.last_judged_harness(
        session, scenario_id=run.scenario_id, excluding=run.id
    )
    if not isinstance(previous, dict) or not previous:
        # Nothing to compare against: no earlier verdict, or a snapshot that is
        # not a mapping — `harness_config` is JSONB and a row written by hand
        # can hold anything.
        return []

    # Only keys the previous snapshot actually recorded. `judge_provider` and
    # `judge_temperature` arrived with this slice, so every older row is
    # missing them — comparing against that absence would announce a judge
    # change on the next run of every scenario in the database.
    changed = {
        key: {"previous": previous.get(key), "current": harness.get(key)}
        for key in _JUDGE_KEYS
        if key in previous and previous.get(key) != harness.get(key)
    }
    # The judge's transcriber (#502), only between two runs that had one: a
    # text run transcribes nothing, and a scenario run in both modalities
    # would otherwise announce a change at every switch.
    changed |= {
        key: {"previous": previous[key], "current": harness[key]}
        for key in _TRANSCRIPTION_KEYS
        if previous.get(key) is not None
        and harness.get(key) is not None
        and previous[key] != harness[key]
    }
    if not changed:
        return []
    return [
        {
            "code": "judge_changed",
            "message": (
                "this scenario's previous verdict was decided by a different "
                "judge: "
                + "; ".join(
                    f"{key} {entry['previous']!r} -> {entry['current']!r}"
                    for key, entry in changed.items()
                )
                + ". A result that moved may be the judge moving, not the agent."
            ),
            "judge": changed,
        }
    ]


def warn_worker_stale(harness: dict[str, Any]) -> list[dict[str, Any]]:
    """Say so when the worker is older than the code it is running.

    The failure this exists for is silent by construction: the run succeeds,
    the verdict looks ordinary, and the feature the scenario depends on was
    simply not in the process. It belongs on the run rather than in a log,
    because the log is not what anyone reads when a result surprises them.
    """
    if not harness.get("worker_stale"):
        return []
    return [
        {
            "code": "worker_stale",
            "message": (
                "this run was executed by a worker started at "
                f"{harness.get('worker_started_at')}, before the code it runs "
                f"was last changed ({harness.get('worker_source_mtime')}). "
                "Anything added since is not in this result — restart the "
                "eval worker."
            ),
            "worker_started_at": harness.get("worker_started_at"),
            "worker_source_mtime": harness.get("worker_source_mtime"),
        }
    ]
