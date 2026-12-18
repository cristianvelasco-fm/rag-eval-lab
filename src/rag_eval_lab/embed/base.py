from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """Turns text into fixed-size dense vectors."""

    name: str
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed documents or chunks to be indexed."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...
