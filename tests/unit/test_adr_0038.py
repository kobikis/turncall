"""ADR-0038 is complete (#584): its "Not adopted" section lists the eight
pipecat 1.19 follow-ups in the rank #580 set, with their issue numbers, and no
placeholder is left anywhere in it."""

import re
from pathlib import Path

ADR = Path(__file__).resolve().parents[2] / "adr/0038-pipecat-119.md"

# Rank order from spec #580; numbers as filed in kobikis/turncall.
FOLLOW_UPS = [
    (586, "gemini-4-live"),
    (587, "retry_on_failover"),
    (588, "S3RecordingStorage"),
    (589, "Scribe v3"),
    (590, "xAI STT `format`"),
    (591, "safety_identifier"),
    (592, "expression_policy"),
    (593, "user_idle_on_client_connected"),
]


def _section(text: str, heading: str) -> str:
    return text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_not_adopted_lists_the_eight_follow_ups_in_rank_order() -> None:
    items = re.findall(
        r"^(\d+)\. (.+)$", _section(ADR.read_text(), "Not adopted"), re.M
    )
    assert [int(n) for n, _ in items] == list(range(1, 9))
    for (_, line), (number, topic) in zip(items, FOLLOW_UPS, strict=True):
        assert f"#{number}" in line and topic in line


def test_no_placeholder_is_left() -> None:
    text = ADR.read_text()
    # The draft's markers, not the word "placeholder" in prose about serializers.
    assert not re.search(r"_Placeholder|\bTBD\b|\bTODO\b|#\?|Status:\*\* Draft", text)
    assert "**Status:** Accepted" in text
