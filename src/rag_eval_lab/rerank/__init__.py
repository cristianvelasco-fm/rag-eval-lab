"""Cross-encoder rerankers."""

from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.rerank.fastembed import FastReranker
from rag_eval_lab.rerank.overlap import OverlapReranker
from rag_eval_lab.settings import Settings


def make_reranker(settings: Settings) -> Reranker:
    """Build the reranker matching `settings.embedder`: the offline fake for `hash`."""
    if settings.embedder == "hash":
        return OverlapReranker()
    return FastReranker(
        settings.reranker_model,
        threads=settings.reranker_threads,
        batch_size=settings.reranker_batch_size,
        max_length=settings.reranker_max_length,
    )


__all__ = ["FastReranker", "OverlapReranker", "Reranker", "make_reranker"]
