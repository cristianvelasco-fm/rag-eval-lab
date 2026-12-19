from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    """Scores how well each text answers a query, jointly with the query."""

    name: str

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one relevance score per text, in the order of `texts`; higher is better."""
        ...
