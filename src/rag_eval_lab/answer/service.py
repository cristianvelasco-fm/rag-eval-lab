"""Answer a query: retrieve documents, read their stored text and extract cited sentences."""

import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.answer.base import Answer, Extractor, SourceDocument
from rag_eval_lab.db.models import Document as DocumentRow
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.retrieve.search import RERANK_DEPTH, Strategy, search
from rag_eval_lab.tracing import stage


class DocumentTextMissingError(Exception):
    """Raised when a retrieved document has no stored text (an index built before it existed)."""


async def answer(
    session: AsyncSession,
    index_name: str,
    query: str,
    strategy: Strategy,
    k_docs: int,
    max_sentences: int,
    extractor: Extractor,
    embedder: Embedder,
    reranker: Reranker | None,
    candidates: int = 100,
    rerank_depth: int = RERANK_DEPTH,
) -> tuple[Answer, list[str]]:
    """Answer `query` with sentences of the top `k_docs` documents of `strategy`.

    The documents are retrieved with `search`, their full text is read from
    `documents.text` in one query, and `extractor` picks at most `max_sentences` sentences.
    Returns the answer and the ids of the retrieved documents, best first. When nothing is
    retrieved the answer is empty and has no citations.

    Raises:
        DocumentTextMissingError: if a retrieved document has no stored text; re-ingesting
            the index fills it without re-embedding.
        ValueError, UnknownIndexError: as `search`.
    """
    results = await search(
        session,
        index_name,
        query,
        strategy,
        k_docs,
        embedder,
        candidates=candidates,
        reranker=reranker,
        rerank_depth=rerank_depth,
    )
    doc_ids = [r.doc_id for r in results]
    if not doc_ids:
        return Answer("", []), doc_ids

    with stage("load_text"):
        rows = await session.execute(
            select(DocumentRow.doc_id, DocumentRow.text).where(
                DocumentRow.index_name == index_name, DocumentRow.doc_id.in_(doc_ids)
            )
        )
        texts = dict(rows.all())
    missing = [doc_id for doc_id in doc_ids if texts.get(doc_id) is None]
    if missing:
        raise DocumentTextMissingError(
            f"the text of {len(missing)} retrieved document(s) is not stored in index "
            f"{index_name!r}; run `make index` to fill it"
        )
    docs = [
        SourceDocument(doc_id, rank, texts[doc_id] or "") for rank, doc_id in enumerate(doc_ids)
    ]
    with stage("extract"):
        # Embedding is CPU-bound and synchronous: keep it off the event loop.
        extracted = await asyncio.to_thread(extractor.extract, query, docs, max_sentences)
    return extracted, doc_ids
