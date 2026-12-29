"""CLAUDE.md stays short, and lists every page of the reference it points to.

Claude Code loads CLAUDE.md into every session. It had grown to 248 KB, and in
benchmarks those instructions were 40-55% of what a task cost. The details
live in docs/agents/reference/, which an agent reads by area, so a page nobody
lists is a page nobody reads.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs" / "agents" / "reference"
CLAUDE_MD = (ROOT / "CLAUDE.md").read_text()
MAX_BYTES = 16_000


def test_claude_md_is_short_enough_to_load_into_every_session() -> None:
    size = len(CLAUDE_MD.encode())

    assert size <= MAX_BYTES, (
        f"CLAUDE.md is {size} bytes, over {MAX_BYTES}: move the detail to a page in docs/agents/reference/"
    )


def test_claude_md_lists_every_reference_page_once() -> None:
    listed = re.findall(r"\]\(docs/agents/reference/([\w-]+\.md)\)", CLAUDE_MD)

    assert sorted(listed) == sorted(page.name for page in REFERENCE.glob("*.md"))
