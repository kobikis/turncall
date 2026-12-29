"""The copied `pipecat-architecture` skill is Pipecat's text word for word.

The only lines TurnCall adds sit in one block right after the frontmatter,
between the two markers below: the "In TurnCall" note, the Pipecat source
commit and the BSD-2 licence line (#584, ADR-0038). Removing that block must
give back the upstream file byte for byte, so a rewrite for TurnCall fails here.
"""

import hashlib
from pathlib import Path

SKILL = (
    Path(__file__).resolve().parents[2] / ".claude/skills/pipecat-architecture/SKILL.md"
)

# sha256 of pipecat-ai/pipecat .claude/skills/pipecat-architecture/SKILL.md at
# 8f9bdd1f0ba91a40c81f119f43a4a2339e6c79a2, downloaded from
# raw.githubusercontent.com (the same bytes as main on 2026-12-29).
UPSTREAM_SHA256 = "9dafeec5e7b39ef81d943d7f324701bcf0ba31300c9c34c24fd4da54408ecba3"
SOURCE_COMMIT = "8f9bdd1f0ba91a40c81f119f43a4a2339e6c79a2"

BEGIN = "<!-- turncall: begin -->\n"
END = "<!-- turncall: end -->\n"


def _split() -> tuple[str, str]:
    text = SKILL.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN, 1)
    added, tail = rest.split(END, 1)
    return head + tail, added


def test_without_turncalls_block_the_skill_is_upstreams_text() -> None:
    upstream, _ = _split()
    assert hashlib.sha256(upstream.encode("utf-8")).hexdigest() == UPSTREAM_SHA256


def test_the_block_holds_only_the_note_the_source_commit_and_the_licence() -> None:
    _, added = _split()
    paragraphs = [p for p in added.strip().split("\n\n") if p]
    assert len(paragraphs) == 3
    note, source, licence = paragraphs
    assert "In TurnCall" in note
    assert "src/pipecat/" in note and "/home/agent/venv" in note
    assert "`AGENTS.md`" in note and "`CLAUDE.md`" in note
    assert SOURCE_COMMIT in source
    assert "BSD 2-Clause" in licence


def test_the_frontmatter_still_opens_the_file() -> None:
    text = SKILL.read_text(encoding="utf-8")
    assert text.startswith("---\nname: pipecat-architecture\n")
