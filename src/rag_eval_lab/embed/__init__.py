"""Text embedders."""

from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.embed.fastembed import FastEmbedder
from rag_eval_lab.embed.hashing import HashEmbedder
from rag_eval_lab.settings import Settings


def make_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by `settings.embedder`."""
    if settings.embedder == "hash":
        return HashEmbedder(settings.embedding_dim)
    return FastEmbedder(settings.embedding_model)


__all__ = ["Embedder", "FastEmbedder", "HashEmbedder", "make_embedder"]
