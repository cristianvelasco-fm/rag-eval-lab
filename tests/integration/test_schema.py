import asyncio

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.integration

INDEXES = {"chunks_embedding_hnsw_idx", "chunks_tsv_gin_idx", "chunks_text_bm25_idx"}


async def _indexes(session: AsyncSession) -> set[str]:
    rows = await session.execute(
        text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
    )
    return {name for (name,) in rows}


async def test_extensions_and_tables_exist(db_session: AsyncSession) -> None:
    extensions = await db_session.execute(text("SELECT extname FROM pg_extension"))
    assert {"vector", "pg_search"} <= {name for (name,) in extensions}

    tables = await db_session.execute(
        text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
    )
    assert {"documents", "chunks"} <= {name for (name,) in tables}

    assert await _indexes(db_session) >= INDEXES


async def test_downgrade_upgrade_roundtrip(db_session: AsyncSession, alembic_cfg: Config) -> None:
    await db_session.rollback()
    # env.py starts its own event loop, so run Alembic in a worker thread.
    await asyncio.to_thread(command.downgrade, alembic_cfg, "base")
    remaining = await db_session.execute(
        text("SELECT table_name FROM information_schema.tables WHERE table_name = 'chunks'")
    )
    assert remaining.first() is None

    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    assert await _indexes(db_session) >= INDEXES
