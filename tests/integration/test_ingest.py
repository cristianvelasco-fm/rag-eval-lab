from collections.abc import Sequence
from pathlib import Path

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import Document, load_beir
from rag_eval_lab.db.models import Chunk
from rag_eval_lab.db.models import Document as DocumentRow
from rag_eval_lab.embed import HashEmbedder
from rag_eval_lab.ingest import PROFILES, IngestResult, UnknownIndexError, content_hash, ingest

pytestmark = pytest.mark.integration

INDEX = "fixed-256"
MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


@pytest.fixture
def docs() -> list[Document]:
    return load_beir(MINI).corpus


class CountingEmbedder:
    def __init__(self) -> None:
        self._inner = HashEmbedder()
        self.name = self._inner.name
        self.dim = self._inner.dim
        self.calls = 0
        self.texts = 0

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        self.texts += len(texts)
        return self._inner.embed_passages(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


class WrongDimEmbedder:
    name = "wrong-dim"
    dim = 8

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] * self.dim for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * self.dim


async def _count(session: AsyncSession, model: type) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


async def test_ingest_counts(db_session: AsyncSession, docs: list[Document]) -> None:
    result = await ingest(db_session, INDEX, docs, HashEmbedder())
    assert result == IngestResult(ingested=len(docs), skipped=0, replaced=0)
    assert await _count(db_session, DocumentRow) == len(docs)
    assert await _count(db_session, Chunk) >= len(docs)


async def test_reingest_is_idempotent(db_session: AsyncSession, docs: list[Document]) -> None:
    embedder = HashEmbedder()
    await ingest(db_session, INDEX, docs, embedder)
    chunks_before = await _count(db_session, Chunk)
    result = await ingest(db_session, INDEX, docs, embedder)
    assert result == IngestResult(ingested=0, skipped=len(docs), replaced=0)
    assert await _count(db_session, Chunk) == chunks_before


async def test_changed_document_replaces_chunks(
    db_session: AsyncSession, docs: list[Document]
) -> None:
    embedder = HashEmbedder()
    await ingest(db_session, INDEX, docs, embedder)
    first = Document(docs[0].id, docs[0].title, "completely different replacement text")
    edited = [first, *docs[1:]]
    result = await ingest(db_session, INDEX, edited, embedder)
    assert result == IngestResult(ingested=0, skipped=len(docs) - 1, replaced=1)
    rows = await db_session.execute(select(Chunk.text).where(Chunk.doc_id == first.id))
    texts = list(rows.scalars())
    assert len(texts) == 1
    assert "replacement" in texts[0]
    stored = (
        await db_session.execute(
            select(DocumentRow.content_hash).where(DocumentRow.doc_id == first.id)
        )
    ).scalar_one()
    assert stored == content_hash(first, PROFILES[INDEX], embedder.name)


async def test_unknown_index_raises(db_session: AsyncSession, docs: list[Document]) -> None:
    with pytest.raises(UnknownIndexError):
        await ingest(db_session, "nope", docs, HashEmbedder())
    assert await _count(db_session, DocumentRow) == 0


async def test_duplicate_ids_in_one_call_raise(
    db_session: AsyncSession, docs: list[Document]
) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        await ingest(db_session, INDEX, [*docs, docs[0]], HashEmbedder())
    assert await _count(db_session, DocumentRow) == 0


async def test_batch_size_smaller_than_corpus(
    db_session: AsyncSession, docs: list[Document]
) -> None:
    embedder = CountingEmbedder()
    result = await ingest(db_session, INDEX, docs, embedder, batch_size=2)
    assert result == IngestResult(ingested=len(docs), skipped=0, replaced=0)
    assert await _count(db_session, DocumentRow) == len(docs)
    assert embedder.calls == -(-len(docs) // 2)


async def test_embedder_called_only_for_new_or_changed(
    db_session: AsyncSession, docs: list[Document]
) -> None:
    embedder = CountingEmbedder()
    await ingest(db_session, INDEX, docs, embedder)
    assert embedder.calls == 1
    embedder.calls = embedder.texts = 0
    await ingest(db_session, INDEX, docs, embedder)
    assert embedder.calls == 0
    edited = [Document(docs[0].id, docs[0].title, "changed body"), *docs[1:]]
    await ingest(db_session, INDEX, edited, embedder)
    assert embedder.calls == 1
    assert embedder.texts == 1


async def test_wrong_embedding_dim_raises(db_session: AsyncSession, docs: list[Document]) -> None:
    with pytest.raises(ValueError, match="384"):
        await ingest(db_session, INDEX, docs, WrongDimEmbedder())
    assert await _count(db_session, DocumentRow) == 0


async def test_ingest_stores_document_text(db_session: AsyncSession, docs: list[Document]) -> None:
    await ingest(db_session, INDEX, docs, HashEmbedder())
    rows = await db_session.execute(select(DocumentRow.doc_id, DocumentRow.text))
    assert dict(rows.all()) == {d.id: d.text for d in docs}


async def test_reingest_backfills_text_without_reembedding(
    db_session: AsyncSession, docs: list[Document]
) -> None:
    embedder = CountingEmbedder()
    await ingest(db_session, INDEX, docs, embedder)
    target = docs[0]
    await db_session.execute(
        update(DocumentRow).where(DocumentRow.doc_id == target.id).values(text=None)
    )
    await db_session.commit()
    ids_before = set(
        (await db_session.execute(select(Chunk.id).where(Chunk.doc_id == target.id))).scalars()
    )
    embedder.calls = embedder.texts = 0

    result = await ingest(db_session, INDEX, docs, embedder)

    assert result == IngestResult(ingested=0, skipped=len(docs) - 1, replaced=0, backfilled=1)
    assert embedder.calls == 0
    ids_after = set(
        (await db_session.execute(select(Chunk.id).where(Chunk.doc_id == target.id))).scalars()
    )
    assert ids_after == ids_before
    stored = (
        await db_session.execute(select(DocumentRow.text).where(DocumentRow.doc_id == target.id))
    ).scalar_one()
    assert stored == target.text
