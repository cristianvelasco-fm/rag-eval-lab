"""Extractive answers: sentences of the retrieved documents, each with a verifiable citation."""

from rag_eval_lab.answer.base import Answer, Citation, Extractor, SourceDocument
from rag_eval_lab.answer.lead import LeadExtractor
from rag_eval_lab.answer.similarity import SimilarityExtractor
from rag_eval_lab.embed.base import Embedder

EXTRACTORS = ("similarity", "lead")


def make_extractor(name: str, embedder: Embedder) -> Extractor:
    """Build the extractor called `name`.

    Raises:
        ValueError: if `name` is not in `EXTRACTORS`.
    """
    if name == "lead":
        return LeadExtractor()
    if name == "similarity":
        return SimilarityExtractor(embedder)
    raise ValueError(f"unknown extractor {name!r}; available: {list(EXTRACTORS)}")


__all__ = [
    "EXTRACTORS",
    "Answer",
    "Citation",
    "Extractor",
    "LeadExtractor",
    "SimilarityExtractor",
    "SourceDocument",
    "make_extractor",
]
