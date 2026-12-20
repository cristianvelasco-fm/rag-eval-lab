"""Search strategies: one entry point over the lexical, dense and hybrid retrievers."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.db.models import Document as DocumentRow
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.ingest import PROFILES, UnknownIndexError
from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.retrieve.dense import dense_rows
from rag_eval_lab.retrieve.fusion import Hit, aggregate_max, linear, rerank_prefix, rrf
from rag_eval_lab.retrieve.lexical import ChunkRow, bm25_rows, ts_rank_rows
from rag_eval_lab.tracing import stage

Strategy = Literal[
    "bm25", "ts_rank", "dense", "hybrid_rrf", "hybrid_linear", "hybrid_linear_rerank"
]

MAX_K = 100
# Default number of documents of the hybrid linear ranking that the cross-encoder rescores.
RERANK_DEPTH = 100


@dataclass
class SearchResult:
    doc_id: str
    score: float
    snippet: str


def _best_chunk_text(rows: Sequence[ChunkRow]) -> dict[str, str]:
    """Text of each document's best chunk; `rows` are ordered best first."""
    best: dict[str, str] = {}
    for doc_id, _, chunk_text in rows:
        best.setdefault(doc_id, chunk_text)
    return best


def _hits(rows: Sequence[ChunkRow]) -> list[Hit]:
    return aggregate_max((doc_id, score) for doc_id, score, _ in rows)


async def search(
    session: AsyncSession,
    index_name: str,
    query: str,
    strategy: Strategy,
    k: int,
    embedder: Embedder,
    candidates: int = 100,
    reranker: Reranker | None = None,
    rerank_depth: int = RERANK_DEPTH,
) -> list[SearchResult]:
    """Return the top `k` documents for `query` using `strategy`.

    Each retriever fetches `candidates` chunks, which are collapsed to documents by their
    best chunk. Hybrid strategies fuse BM25 with the dense list. The snippet is the text of
    the document's best chunk (the dense one for hybrids, when the dense list has it).
    `hybrid_linear_rerank` reorders the top `rerank_depth` documents of the hybrid
    linear ranking by the `reranker` score of (query, best chunk text); the rest follow in
    hybrid linear order.

    Raises:
        ValueError: if the query is blank, `k` is outside 1..100, the strategy is unknown or
            `hybrid_linear_rerank` is requested without a `reranker`.
        UnknownIndexError: if `index_name` has no profile or holds no documents.
    """
    # NUL bytes cannot be stored in PostgreSQL text; treat them as separators.
    query = query.replace("\x00", " ")
    if not query.strip():
        raise ValueError("query must not be blank")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
    if strategy not in get_args(Strategy):
        raise ValueError(f"unknown strategy {strategy!r}; available: {list(get_args(Strategy))}")
    if strategy == "hybrid_linear_rerank" and reranker is None:
        raise ValueError(f"strategy {strategy!r} needs a reranker")
    if index_name not in PROFILES:
        raise UnknownIndexError(f"unknown index {index_name!r}; available: {sorted(PROFILES)}")
    has_documents = await session.scalar(
        select(exists().where(DocumentRow.index_name == index_name))
    )
    if not has_documents:
        raise UnknownIndexError(f"index {index_name!r} has no documents")

    # The retrievers run one after another: an AsyncSession is not safe for concurrent use.
    lexical: list[ChunkRow] = []
    dense: list[ChunkRow] = []
    if strategy in ("bm25", "hybrid_rrf", "hybrid_linear", "hybrid_linear_rerank"):
        with stage("bm25"):
            lexical = await bm25_rows(session, index_name, query, candidates)
    elif strategy == "ts_rank":
        with stage("ts_rank"):
            lexical = await ts_rank_rows(session, index_name, query, candidates)
    if strategy in ("dense", "hybrid_rrf", "hybrid_linear", "hybrid_linear_rerank"):
        with stage("embed"):
            # Embedding is CPU-bound and synchronous: keep it off the event loop.
            vector = await asyncio.to_thread(embedder.embed_query, query)
        with stage("dense"):
            dense = await dense_rows(session, index_name, vector, candidates)

    with stage("fuse"):
        if strategy in ("bm25", "ts_rank"):
            ranked = _hits(lexical)
        elif strategy == "dense":
            ranked = _hits(dense)
        elif strategy == "hybrid_rrf":
            ranked = rrf([_hits(lexical), _hits(dense)], k=60)
        else:
            ranked = linear(_hits(lexical), _hits(dense), alpha=0.5)

        snippets = _best_chunk_text(lexical)
        snippets.update(_best_chunk_text(dense))  # dense wins when both retrievers ranked a doc
    if strategy == "hybrid_linear_rerank":
        assert reranker is not None  # checked above
        pool = ranked[:rerank_depth]
        with stage("rerank"):
            # Cross-encoder scoring is CPU-bound and synchronous: keep it off the event loop.
            scores = await asyncio.to_thread(
                reranker.rerank, query, [snippets.get(h.doc_id, "") for h in pool]
            )
        ranked = rerank_prefix(ranked, scores, rerank_depth)
    return [SearchResult(h.doc_id, h.score, snippets.get(h.doc_id, "")) for h in ranked[:k]]
