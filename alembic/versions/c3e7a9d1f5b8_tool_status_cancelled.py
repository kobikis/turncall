"""tool_status gains `cancelled`: a tool call stopped while it ran (#504)

A cancellable async tool the model cancelled through its `cancel_<name>`
tool, a sync one the caller talked over, or one the call ended under: its
`tool_invocations` row ends `cancelled`, told apart from a timeout or a
failure.

Revision ID: c3e7a9d1f5b8
Revises: b7d1f3a9c5e2
Create Date: 2026-12-04
"""

from collections.abc import Sequence

from alembic import op

revision: str = "c3e7a9d1f5b8"
down_revision: str | None = "b7d1f3a9c5e2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Outside a transaction: a new enum value cannot be used in the
    # transaction that adds it. IF NOT EXISTS, so a re-run after a downgrade
    # (which cannot drop it) is a no-op.
    with op.get_context().autocommit_block():
        op.execute("ALTER TYPE tool_status ADD VALUE IF NOT EXISTS 'cancelled'")


def downgrade() -> None:
    # Postgres cannot drop an enum value; it stays, unused. The rows using it
    # read as failed, which is what an earlier build can say of them.
    op.execute(
        "UPDATE tool_invocations SET status = 'failed' WHERE status::text = 'cancelled'"
    )
