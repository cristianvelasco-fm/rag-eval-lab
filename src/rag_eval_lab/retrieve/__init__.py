"""Retrieval: lexical, dense and hybrid search over the chunk index."""

from rag_eval_lab.retrieve.dense import dense_chunks
from rag_eval_lab.retrieve.fusion import Hit, aggregate_max, linear, reorder, rerank_prefix, rrf
from rag_eval_lab.retrieve.lexical import bm25_chunks, ts_rank_chunks
from rag_eval_lab.retrieve.search import SearchResult, Strategy, search

__all__ = [
    "Hit",
    "SearchResult",
    "Strategy",
    "aggregate_max",
    "bm25_chunks",
    "dense_chunks",
    "linear",
    "reorder",
    "rerank_prefix",
    "rrf",
    "search",
    "ts_rank_chunks",
]
