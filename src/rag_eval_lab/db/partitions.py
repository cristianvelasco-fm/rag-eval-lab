"""Per-index partitions of the `chunks` table.

`chunks` is LIST-partitioned by `index_name`, one partition per chunking profile, so every
profile gets its own BM25 statistics (see ADR-0006). DDL cannot bind parameters, so the
partition identifier is derived from a validated index name and quoted before it is
interpolated.
"""

import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

INDEX_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*")
PARTITION_PREFIX = "chunks_"
# PostgreSQL truncates identifiers at 63 bytes; refuse names that would collide silently.
MAX_INDEX_NAME_LENGTH = 63 - len(PARTITION_PREFIX)


def validate_index_name(index_name: str) -> str:
    """Return `index_name` if it can safely name a partition, otherwise raise ValueError.

    Allowed: lowercase letters, digits and hyphens, starting with a letter or digit.
    """
    if not INDEX_NAME_PATTERN.fullmatch(index_name) or len(index_name) > MAX_INDEX_NAME_LENGTH:
        raise ValueError(
            f"invalid index name {index_name!r}: use lowercase letters, digits and hyphens "
            f"(starting with a letter or digit), at most {MAX_INDEX_NAME_LENGTH} characters"
        )
    return index_name


def partition_name(index_name: str) -> str:
    """Deterministic partition table name, e.g. `fixed-256` -> `chunks_fixed_256`."""
    return PARTITION_PREFIX + validate_index_name(index_name).replace("-", "_")


async def ensure_partition(session: AsyncSession, index_name: str) -> None:
    """Create the partition of `chunks` holding `index_name`, if it does not exist yet.

    The existence check comes first so that re-ingesting does not take the DDL lock on
    `chunks`. The caller owns the transaction: this function does not commit.
    """
    name = partition_name(index_name)
    exists = await session.execute(text("SELECT to_regclass(:name)"), {"name": name})
    if exists.scalar_one() is not None:
        return
    quoted = session.get_bind().dialect.identifier_preparer.quote(name)
    literal = "'" + index_name.replace("'", "''") + "'"
    await session.execute(
        text(f"CREATE TABLE IF NOT EXISTS {quoted} PARTITION OF chunks FOR VALUES IN ({literal})")
    )
