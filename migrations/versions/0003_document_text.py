"""Store the full text of each document.

Answer extraction cites sentences of the original document, and the chunks cannot give it
back: they normalise whitespace, the first one carries the title and word windows overlap.
The column is nullable so existing rows survive; re-ingesting an index fills it without
re-embedding anything.

Revision ID: 0003
Revises: 0002
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN text text")


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP COLUMN text")
