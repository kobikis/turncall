"""A judge that could not decide is `errored`, never `failed` (#501).

pipecat 1.17 reports a judge call that failed twice as a `judge_no_verdict`
assertion failure, its reason the call's error. Read as any other failure, an
out-of-credits judge would report the agent regressing. Canned results, as in
`test_eval_result_mapping.py`: what is covered is the mapping, and that the
judge's error reaches the entry with its credentials masked.
"""

import pytest

from tests.unit.eval_results import (
    failure,
    metric_score,
    parsed,
    script_result,
    simulation_result,
    turn_result,
)
from turncall.cli.verdict import EXIT_ERRORED, exit_code
from turncall.domain.enums import EvalRunStatus
from turncall.evals.result_mapping import (
    derive_status,
    errored_entry,
    map_script_result,
    map_simulation_result,
)

pytestmark = pytest.mark.unit

KEY = "sk-proj-AbCdEf0123456789abcdefXYZ"
JUDGE_ERROR = (
    "judge said none: judge call failed: Error code: 401 - "
    f"{{'error': {{'message': 'Incorrect API key provided: {KEY}'}}}}"
)


def _no_verdict(turn: int = 0):
    return failure(
        turn_index=turn,
        event_name="llm_response",
        kind="judge_no_verdict",
        reason=JUDGE_ERROR,
    )


def _script(*failures):
    return map_script_result(
        script_result(
            passed=False,
            failures=list(failures),
            turns=[turn_result(0, status="failed", failures=list(failures))],
        ),
        iteration=1,
        parsed=parsed("What are your hours?"),
    )


class TestAScriptedIteration:
    def test_a_judge_with_no_verdict_is_errored_not_failed(self) -> None:
        outcome = _script(_no_verdict())
        assert outcome.passed is None
        assert outcome.entry["passed"] is None
        assert derive_status([outcome]) == (EvalRunStatus.ERRORED, 0, 0)

    def test_the_entry_carries_the_judges_error_masked(self) -> None:
        entry = _script(_no_verdict()).entry
        assert entry["error"].startswith("the judge gave no verdict: turn 0: ")
        assert "Incorrect API key provided" in entry["error"]
        assert KEY not in entry["error"]
        assert "[REDACTED]" in entry["error"]

    def test_the_failure_is_kept_and_masked_too(self) -> None:
        """Every place the reason is stored is masked, not only `error`."""
        entry = _script(_no_verdict()).entry
        [stored] = entry["failures"]
        assert stored["kind"] == "judge_no_verdict"
        assert KEY not in stored["reason"]
        assert KEY not in str(entry["turns"])

    def test_the_transcript_survives(self) -> None:
        """The conversation ran; only the judging did not."""
        entry = _script(_no_verdict()).entry
        assert entry["transcript"][0] == {
            "role": "user",
            "content": "What are your hours?",
        }

    def test_a_real_failure_beside_it_is_still_a_failure(self) -> None:
        """With `stop_on_failure` off, a turn the agent got wrong is a verdict
        about the agent, whatever the judge did on another turn."""
        outcome = _script(failure(turn_index=0), _no_verdict(turn=1))
        assert outcome.passed is False
        assert outcome.entry["error"] is None
        assert KEY not in str(outcome.entry["failures"])

    def test_a_judge_that_said_no_is_a_failure(self) -> None:
        outcome = _script(
            failure(kind="judge_no", reason="judge said no: it never gave hours")
        )
        assert outcome.passed is False
        assert outcome.entry["error"] is None

    def test_a_reason_that_is_not_the_judges_is_stored_as_written(self) -> None:
        """A `text_contains` miss quotes the agent; masking it would alter it."""
        said = "does not contain 'token: 42'"
        outcome = _script(failure(kind="text_mismatch", reason=said))
        assert outcome.entry["failures"][0]["reason"] == said


class TestASimulation:
    def test_no_verdict_on_the_goal_is_errored_with_the_conversation(self) -> None:
        """pipecat reports it as the run's `error`, `failure_kind`
        `judge_no_verdict`. Unlike a harness error, the conversation is kept."""
        outcome = map_simulation_result(
            simulation_result(
                succeeded=False,
                error=JUDGE_ERROR,
                reason=JUDGE_ERROR,
                failure_kind="judge_no_verdict",
            ),
            iteration=1,
        )
        assert outcome.passed is None
        assert outcome.entry["error"].startswith("the judge gave no verdict: the goal")
        assert KEY not in str(outcome.entry)
        assert outcome.entry["transcript"], "the conversation finished"

    def test_a_metric_short_only_of_judged_turns_is_errored(self) -> None:
        unjudged = metric_score(
            passed=False,
            score=0.0,
            failure_kind="judge_no_verdict",
            reason=f"turn 1: {JUDGE_ERROR}",
        )
        outcome = map_simulation_result(
            simulation_result(metrics=[unjudged]), iteration=1
        )
        assert outcome.passed is None
        assert outcome.entry["error"].startswith(
            "the judge gave no verdict: politeness: "
        )
        assert KEY not in str(outcome.entry)

    def test_a_metric_the_judge_scored_no_is_a_failure(self) -> None:
        short = metric_score(passed=False, score=0.5, failure_kind="judge_no")
        outcome = map_simulation_result(simulation_result(metrics=[short]), iteration=1)
        assert outcome.passed is False

    def test_a_missed_goal_beside_an_unjudged_metric_is_a_failure(self) -> None:
        unjudged = metric_score(
            passed=False, score=0.0, failure_kind="judge_no_verdict"
        )
        outcome = map_simulation_result(
            simulation_result(succeeded=False, metrics=[unjudged]), iteration=1
        )
        assert outcome.passed is False

    def test_a_harness_error_is_unchanged(self) -> None:
        outcome = map_simulation_result(
            simulation_result(error="persona LLM connection refused"), iteration=1
        )
        assert outcome.passed is None
        assert outcome.entry["error"] == "persona LLM connection refused"


def test_the_cli_exits_2_for_a_run_with_no_verdict() -> None:
    """The run is `errored`, and the CLI's precedence is unchanged: 2, not 1."""
    outcome = _script(_no_verdict())
    status, _, _ = derive_status([outcome])
    assert exit_code([{"status": status.value}]) == EXIT_ERRORED == 2


def test_no_verdict_beside_passes_counts_like_any_errored_iteration() -> None:
    """A judge with no verdict errors its iteration the way a harness timeout
    does (`errored_entry`, unchanged from main): it counts toward neither rate,
    so a run whose other iterations passed reports `passed` (CLI exit 0), and
    only a run with no verdict at all is `errored` (#521 review)."""
    passing = map_script_result(
        script_result(passed=True, turns=[turn_result(0)]),
        iteration=1,
        parsed=parsed("What are your hours?"),
    )
    no_verdict = derive_status([passing, _script(_no_verdict())])
    timed_out = derive_status([passing, errored_entry(2, "iteration timed out")])
    assert no_verdict == timed_out == (EvalRunStatus.PASSED, 1, 0)
