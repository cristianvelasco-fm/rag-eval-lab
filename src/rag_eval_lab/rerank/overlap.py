import re
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9]+")


class OverlapReranker:
    """Deterministic reranker: the share of distinct query tokens found in the text.

    Needs no model, so tests and the CI smoke run never download one.
    """

    def __init__(self) -> None:
        self.name = "token-overlap"

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        wanted = set(_TOKEN.findall(query.lower()))
        if not wanted:
            return [0.0] * len(texts)
        return [len(wanted & set(_TOKEN.findall(text.lower()))) / len(wanted) for text in texts]
