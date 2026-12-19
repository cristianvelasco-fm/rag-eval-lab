"""Idempotent ingestion keyed by a content hash."""

import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import cast

from sqlalchemy import Table, bindparam, delete, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.db.models import EMBEDDING_DIM
from rag_eval_lab.db.models import Chunk as ChunkRow
from rag_eval_lab.db.models import Document as DocumentRow
from rag_eval_lab.db.partitions import ensure_partition
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.ingest.chunking import PROFILES, ChunkingProfile, chunk_document

_DOCUMENTS = cast(Table, DocumentRow.__table__)


class UnknownIndexError(ValueError):
    """Raised when an index name has no chunking profile in `PROFILES`."""


@dataclass
class IngestResult:
    ingested: int
    skipped: int
    replaced: int
    # Unchanged documents whose stored text was missing and has been filled in; not re-embedded.
    backfilled: int = 0


def content_hash(doc: Document, profile: ChunkingProfile, embedder_name: str) -> str:
    """SHA-256 of the canonical JSON of everything that determines a document's chunks.

    Changing the text, the title, the chunking profile or the embedder yields a new hash,
    so the document is re-chunked and re-embedded on the next ingestion. Word-window
    profiles leave `split` out of the hashed profile, so hashes stored before the field
    existed stay valid.
    """
    profile_fields = asdict(profile)
    if profile.split == "words":
        del profile_fields["split"]
    payload = {
        "title": doc.title,
        "text": doc.text,
        "profile": profile_fields,
        "embedder": embedder_name,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def ingest(
    session: AsyncSession,
    index_name: str,
    docs: Sequence[Document],
    embedder: Embedder,
    batch_size: int = 64,
) -> IngestResult:
    """Chunk, embed and store `docs` in `index_name`, skipping unchanged documents.

    Documents are processed in batches of `batch_size`. Each batch looks up the stored
    content hashes of its ids in one query and classifies every document as new, unchanged
    (skipped) or changed (its chunks are deleted and re-inserted). Only new and changed
    documents are embedded, with a single `embed_passages` call per batch. An unchanged
    document stored before the `text` column existed only gets its text filled in
    (`backfilled`): its chunks and embeddings are kept.

    Each batch is written in its own transaction and committed before the next one starts.
    If a run crashes midway, the completed batches stay stored and rerunning the same
    input resumes where it stopped, because their documents hash as unchanged.

    Raises:
        UnknownIndexError: if `index_name` is not in `PROFILES`.
        ValueError: if `docs` contains duplicate ids (nothing is written in that case),
            if `batch_size` is below 1, or if the embedder dimension is not 384.
    """
    profile = PROFILES.get(index_name)
    if profile is None:
        raise UnknownIndexError(f"unknown index {index_name!r}; available: {sorted(PROFILES)}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if embedder.dim != EMBEDDING_DIM:
        raise ValueError(
            f"embedder {embedder.name!r} produces {embedder.dim}-dim vectors, "
            f"but the chunks.embedding column is {EMBEDDING_DIM}-dim"
        )
    duplicates = sorted(i for i, n in Counter(d.id for d in docs).items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate document ids in one call: {duplicates[:5]}")

    # Each profile lives in its own partition of `chunks`, created on first use.
    await ensure_partition(session, index_name)
    await session.commit()

    result = IngestResult(ingested=0, skipped=0, replaced=0)
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        rows = await session.execute(
            select(DocumentRow.doc_id, DocumentRow.content_hash, DocumentRow.text.is_(None)).where(
                DocumentRow.index_name == index_name,
                DocumentRow.doc_id.in_([d.id for d in batch]),
            )
        )
        stored = {doc_id: (digest, no_text) for doc_id, digest, no_text in rows.all()}

        pending: list[tuple[Document, str]] = []
        replaced_ids: list[str] = []
        backfill: list[Document] = []
        for doc in batch:
            digest = content_hash(doc, profile, embedder.name)
            if doc.id not in stored:
                pending.append((doc, digest))
            elif stored[doc.id][0] != digest:
                pending.append((doc, digest))
                replaced_ids.append(doc.id)
            elif stored[doc.id][1]:
                backfill.append(doc)
            else:
                result.skipped += 1
        if backfill:
            await session.execute(
                update(_DOCUMENTS)
                .where(
                    _DOCUMENTS.c.index_name == index_name,
                    _DOCUMENTS.c.doc_id == bindparam("b_doc_id"),
                )
                .values(text=bindparam("b_text")),
                [{"b_doc_id": d.id, "b_text": d.text} for d in backfill],
            )
            await session.commit()
            result.backfilled += len(backfill)
        if not pending:
            continue

        chunks = [(doc.id, c) for doc, _ in pending for c in chunk_document(doc, profile)]
        # Embedding is CPU-bound and synchronous: keep it off the event loop.
        vectors = await asyncio.to_thread(embedder.embed_passages, [c.text for _, c in chunks])

        if replaced_ids:
            await session.execute(
                delete(ChunkRow).where(
                    ChunkRow.index_name == index_name, ChunkRow.doc_id.in_(replaced_ids)
                )
            )
        upsert = pg_insert(DocumentRow)
        await session.execute(
            upsert.on_conflict_do_update(
                index_elements=[DocumentRow.index_name, DocumentRow.doc_id],
                set_={
                    "title": upsert.excluded.title,
                    "content_hash": upsert.excluded.content_hash,
                    "text": upsert.excluded.text,
                },
            ),
            [
                {
                    "index_name": index_name,
                    "doc_id": d.id,
                    "title": d.title,
                    "content_hash": h,
                    "text": d.text,
                }
                for d, h in pending
            ],
        )
        await session.execute(
            insert(ChunkRow),
            [
                {
                    "index_name": index_name,
                    "doc_id": doc_id,
                    "ordinal": c.ordinal,
                    "text": c.text,
                    "embedding": vec,
                }
                for (doc_id, c), vec in zip(chunks, vectors, strict=True)
            ],
        )
        await session.commit()
        result.replaced += len(replaced_ids)
        result.ingested += len(pending) - len(replaced_ids)
    return result
