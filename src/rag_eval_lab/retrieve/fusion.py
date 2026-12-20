from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    """A document with a retrieval score."""

    doc_id: str
    score: float


def _ranked(scores: dict[str, float]) -> list[Hit]:
    """Sort by score descending, breaking ties by `doc_id` ascending."""
    items = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(doc_id, score) for doc_id, score in items]


def aggregate_max(chunk_hits: Iterable[tuple[str, float]]) -> list[Hit]:
    """Collapse chunk scores into document scores.

    score(d) = max over the chunks c of d of score(c)

    Documents are sorted by score descending, ties broken by `doc_id` ascending.
    """
    best: dict[str, float] = {}
    for doc_id, score in chunk_hits:
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    return _ranked(best)


def rrf(lists: Sequence[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion over ranked lists.

    score(d) = sum over lists L containing d of 1 / (k + rank_L(d))

    where rank is 1-based (the first element of a list has rank 1). Each input list
    must already be ordered best first. Documents are sorted by score descending,
    ties broken by `doc_id` ascending.
    """
    scores: dict[str, float] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + 1.0 / (k + rank)
    return _ranked(scores)


def _min_max(hits: list[Hit]) -> dict[str, float]:
    """Min-max normalise scores to [0, 1].

    norm(s) = (s - min) / (max - min); if max == min (including a single element)
    every document is normalised to 1.0.
    """
    if not hits:
        return {}
    low = min(h.score for h in hits)
    high = max(h.score for h in hits)
    if high == low:
        return {h.doc_id: 1.0 for h in hits}
    return {h.doc_id: (h.score - low) / (high - low) for h in hits}


def linear(lexical: list[Hit], dense: list[Hit], alpha: float = 0.5) -> list[Hit]:
    """Weighted linear fusion of min-max normalised lists.

    score(d) = alpha * dense_norm(d) + (1 - alpha) * lexical_norm(d)

    A document absent from one list contributes 0 for that list. Documents are
    sorted by score descending, ties broken by `doc_id` ascending.
    """
    lexical_norm = _min_max(lexical)
    dense_norm = _min_max(dense)
    scores = {
        doc_id: alpha * dense_norm.get(doc_id, 0.0) + (1 - alpha) * lexical_norm.get(doc_id, 0.0)
        for doc_id in lexical_norm.keys() | dense_norm.keys()
    }
    return _ranked(scores)


def reorder(hits: Sequence[Hit], scores: Sequence[float]) -> list[Hit]:
    """Reorder `hits` by new `scores`, one per hit, replacing the old scores.

    Documents are sorted by score descending; ties keep their order in `hits`, so the
    result is deterministic whenever `hits` is.

    Raises:
        ValueError: if `hits` and `scores` differ in length.
    """
    if len(hits) != len(scores):
        raise ValueError(f"got {len(scores)} scores for {len(hits)} hits")
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [Hit(hits[i].doc_id, scores[i]) for i in order]


def rerank_prefix(hits: Sequence[Hit], scores: Sequence[float], depth: int) -> list[Hit]:
    """Reorder only the first `depth` of `hits` by `scores`; the rest keep their order after them.

    `scores` holds one score per rescored hit, that is `min(depth, len(hits))` of them. The
    rescored prefix gets the new scores (see `reorder`); the tail keeps its original hits.
    Depth 0 returns `hits` unchanged and a depth of `len(hits)` or more reorders all of them.

    Raises:
        ValueError: if `depth` is negative or `scores` does not match the prefix length.
    """
    if depth < 0:
        raise ValueError(f"depth must not be negative, got {depth}")
    return [*reorder(hits[:depth], scores), *hits[depth:]]
