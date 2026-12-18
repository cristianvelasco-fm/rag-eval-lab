from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import Document, load_beir
from rag_eval_lab.db.partitions import partition_name
from rag_eval_lab.embed import HashEmbedder
from rag_eval_lab.ingest import PROFILES, ChunkingProfile, ingest
from rag_eval_lab.retrieve.lexical import bm25_rows

pytestmark = pytest.mark.integration

INDEX = "fixed-256"
MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"
OTHER = "test-other"
QUERY = "watering"


@pytest.fixture
async def other_profile(
    monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
) -> AsyncIterator[str]:
    """Register a test-only profile and drop its partition afterwards."""
    monkeypatch.setitem(PROFILES, OTHER, ChunkingProfile(OTHER, 64, 8))
    yield OTHER
    await db_session.rollback()
    await db_session.execute(text(f"DROP TABLE IF EXISTS {partition_name(OTHER)}"))
    await db_session.commit()


async def _is_partition(session: AsyncSession, name: str) -> bool:
    row = await session.execute(
        text(
            "SELECT 1 FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
            "WHERE i.inhparent = 'chunks'::regclass AND c.relname = :name"
        ),
        {"name": name},
    )
    return row.first() is not None


async def test_ingest_creates_the_partition_on_demand(
    db_session: AsyncSession, other_profile: str
) -> None:
    name = partition_name(other_profile)
    assert not await _is_partition(db_session, name)

    docs = [Document(id="x1", title="Title", text="alpha beta gamma")]
    await ingest(db_session, other_profile, docs, HashEmbedder())
    assert await _is_partition(db_session, name)

    # Re-ingesting and ingesting more documents leaves the existing partition alone.
    await ingest(db_session, other_profile, docs, HashEmbedder())
    await ingest(
        db_session, other_profile, [Document(id="x2", title="", text="delta")], HashEmbedder()
    )
    assert await _is_partition(db_session, name)
    count = await db_session.execute(
        text(f"SELECT count(*) FROM {name} WHERE index_name = :i"), {"i": other_profile}
    )
    assert count.scalar_one() == 2


async def test_rows_land_in_their_own_partition(
    db_session: AsyncSession, other_profile: str
) -> None:
    await ingest(db_session, INDEX, load_beir(MINI).corpus, HashEmbedder())
    await ingest(
        db_session, other_profile, [Document(id="x1", title="", text="alpha")], HashEmbedder()
    )

    rows = await db_session.execute(
        text("SELECT tableoid::regclass::text, count(*) FROM chunks GROUP BY 1")
    )
    per_partition = {name: count for name, count in rows}
    assert set(per_partition) == {partition_name(INDEX), partition_name(other_profile)}
    assert per_partition[partition_name(other_profile)] == 1


async def test_bm25_scores_of_a_profile_ignore_other_profiles(
    db_session: AsyncSession, other_profile: str
) -> None:
    # BM25 statistics are per partition: adding a profile in which the query term is very
    # frequent (which would collapse its IDF in a shared index) must not move the scores of
    # the first profile.
    embedder = HashEmbedder()
    await ingest(db_session, INDEX, load_beir(MINI).corpus, embedder)
    before = await bm25_rows(db_session, INDEX, QUERY, 10)
    assert before

    flooded = [
        Document(id=f"f{i}", title="", text=f"{QUERY} {QUERY} routine number {i}")
        for i in range(40)
    ]
    await ingest(db_session, other_profile, flooded, embedder)

    after = await bm25_rows(db_session, INDEX, QUERY, 10)
    assert [(doc_id, chunk) for doc_id, _, chunk in after] == [
        (doc_id, chunk) for doc_id, _, chunk in before
    ]
    assert [score for _, score, _ in after] == pytest.approx(
        [score for _, score, _ in before], rel=1e-9
    )

    own = await bm25_rows(db_session, other_profile, QUERY, 10)
    assert len(own) == 10
    assert {doc_id for doc_id, _, _ in own} <= {d.id for d in flooded}
