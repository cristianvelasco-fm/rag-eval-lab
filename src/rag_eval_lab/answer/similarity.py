from collections.abc import Sequence

import numpy as np

from rag_eval_lab.answer.base import Answer, Candidate, SourceDocument, build_answer, candidates
from rag_eval_lab.embed.base import Embedder


class SimilarityExtractor:
    """Picks the sentences closest to the query by cosine similarity of their embeddings.

    The query is embedded as in `search` and the sentences as passages, in one batch. Ties
    are broken by (document rank, position), so the result is deterministic.
    """

    name = "similarity"

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def extract(self, query: str, docs: Sequence[SourceDocument], max_sentences: int) -> Answer:
        found = candidates(docs)
        if not found:
            return build_answer([])
        query_vector = np.asarray(self._embedder.embed_query(query), dtype=np.float64)
        matrix = np.asarray(
            self._embedder.embed_passages([c.text for c in found]), dtype=np.float64
        )
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
        dots = matrix @ query_vector
        scores = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 0)

        ranked = sorted(zip(scores.tolist(), found, strict=True), key=_by_score)
        chosen: list[Candidate] = []
        seen: set[str] = set()
        for _, candidate in ranked:
            if candidate.key in seen:
                continue
            seen.add(candidate.key)
            chosen.append(candidate)
            if len(chosen) == max_sentences:
                break
        return build_answer(chosen)


def _by_score(item: tuple[float, Candidate]) -> tuple[float, int, int]:
    score, candidate = item
    return (-score, candidate.rank, candidate.start)
