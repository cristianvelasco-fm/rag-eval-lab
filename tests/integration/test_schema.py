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


async def test_chunks_is_partitioned_by_index_name(db_session: AsyncSession) -> None:
    row = await db_session.execute(
        text(
            "SELECT c.relkind::text, pg_get_partkeydef(c.oid) FROM pg_class c "
            "WHERE c.relname = 'chunks' AND c.relkind IN ('r', 'p')"
        )
    )
    relkind, partition_key = row.one()
    assert (relkind, partition_key) == ("p", "LIST (index_name)")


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


def _vector(value: float) -> str:
    return "[" + ",".join([str(value)] * 384) + "]"


async def test_migration_preserves_chunks_in_both_directions(
    db_session: AsyncSession, alembic_cfg: Config
) -> None:
    async def stored() -> list[tuple[str, int, str]]:
        rows = await db_session.execute(text("SELECT index_name, id, text FROM chunks ORDER BY id"))
        return [(index_name, chunk_id, body) for index_name, chunk_id, body in rows]

    expected = [("fixed-256", 7, "hello world"), ("other-profile", 42, "foo bar")]
    await db_session.rollback()
    await asyncio.to_thread(command.downgrade, alembic_cfg, "0001")
    try:
        await db_session.execute(
            text(
                "INSERT INTO documents (index_name, doc_id, content_hash) "
                "VALUES ('fixed-256', 'd1', 'h'), ('other-profile', 'd2', 'h')"
            )
        )
        for index_name, chunk_id, body in expected:
            await db_session.execute(
                text(
                    "INSERT INTO chunks (id, index_name, doc_id, ordinal, text, embedding) "
                    "VALUES (:id, :index_name, :doc_id, 0, :text, CAST(:embedding AS vector))"
                ),
                {
                    "id": chunk_id,
                    "index_name": index_name,
                    "doc_id": "d1" if chunk_id == 7 else "d2",
                    "text": body,
                    "embedding": _vector(0.5),
                },
            )
        await db_session.commit()

        await asyncio.to_thread(command.upgrade, alembic_cfg, "0002")
        assert await stored() == expected
        partitions = await db_session.execute(
            text(
                "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
                "WHERE i.inhparent = 'chunks'::regclass"
            )
        )
        assert {name for (name,) in partitions} == {"chunks_fixed_256", "chunks_other_profile"}
        embedding = await db_session.execute(
            text("SELECT embedding::text FROM chunks WHERE id = 7")
        )
        assert embedding.scalar_one() == _vector(0.5)
        # The id sequence continues after the highest copied id.
        new_id = await db_session.execute(
            text(
                "INSERT INTO chunks (index_name, doc_id, ordinal, text, embedding) "
                "VALUES ('fixed-256', 'd1', 1, 'next', CAST(:embedding AS vector)) RETURNING id"
            ),
            {"embedding": _vector(0.5)},
        )
        assert new_id.scalar_one() == 43
        await db_session.commit()

        await db_session.rollback()
        await asyncio.to_thread(command.downgrade, alembic_cfg, "0001")
        assert await stored() == [*expected, ("fixed-256", 43, "next")]
        assert await _indexes(db_session) >= INDEXES
    finally:
        await db_session.rollback()
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")


async def test_documents_has_nullable_text_column(db_session: AsyncSession) -> None:
    row = await db_session.execute(
        text(
            "SELECT data_type, is_nullable FROM information_schema.columns "
            "WHERE table_name = 'documents' AND column_name = 'text'"
        )
    )
    assert row.one() == ("text", "YES")


async def test_document_text_migration_roundtrip_keeps_rows(
    db_session: AsyncSession, alembic_cfg: Config
) -> None:
    await db_session.rollback()
    await asyncio.to_thread(command.downgrade, alembic_cfg, "0002")
    try:
        columns = await db_session.execute(
            text(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'documents'"
            )
        )
        assert "text" not in {name for (name,) in columns}
        await db_session.execute(
            text(
                "INSERT INTO documents (index_name, doc_id, title, content_hash) "
                "VALUES ('fixed-256', 'd1', 'Title', 'h')"
            )
        )
        await db_session.commit()

        await asyncio.to_thread(command.upgrade, alembic_cfg, "0003")
        row = await db_session.execute(
            text("SELECT doc_id, title, content_hash, text FROM documents")
        )
        assert row.one() == ("d1", "Title", "h", None)
    finally:
        await db_session.rollback()
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
