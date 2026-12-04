"""The `openai_live` models a live test runs on (#500)."""

import pytest

# gpt-live-1.1 is the `openai_live` default (#500); gpt-live-1 is kept by an
# agent that names it. `None` leaves `s2s.model` unset, so a run proves what
# the default resolves to as well as how that model behaves.
GPT_LIVE_MODELS = pytest.mark.parametrize(
    ("live_model", "expected_model"),
    [(None, "gpt-live-1.1"), ("gpt-live-1", "gpt-live-1")],
    ids=["default-gpt-live-1.1", "named-gpt-live-1"],
)


def openai_live_s2s(live_model: str | None) -> dict[str, str]:
    """An `openai_live` s2s block, naming `live_model` only when given."""
    return {"provider": "openai_live"} | ({"model": live_model} if live_model else {})
