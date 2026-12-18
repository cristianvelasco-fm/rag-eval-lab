"""Document-level information retrieval metrics.

Definitions, for a ranked list of document ids and qrels mapping doc id to graded relevance:

- nDCG@k: DCG = sum(rel_i / log2(rank_i + 1)) over the top k, where the gain is the graded
  relevance itself and ranks start at 1. IDCG is the DCG of the qrels' relevances sorted in
  descending order and truncated to k. nDCG = DCG / IDCG.
- MRR@k: reciprocal rank of the first relevant document within the top k, else 0.
- Recall@k: relevant documents found in the top k / total relevant documents.

Only documents with rel > 0 count as relevant for MRR and recall. When the qrels contain no
relevant document, every metric is 0.0.
"""

import math
from collections.abc import Iterable

Ranking = list[str]
Qrels = dict[str, int]


def ndcg_at_k(ranking: Ranking, qrels: Qrels, k: int) -> float:
    ideal = sorted((rel for rel in qrels.values() if rel > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1))
    if idcg == 0.0:
        return 0.0
    dcg = sum(
        qrels.get(doc_id, 0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranking[:k], start=1)
        if qrels.get(doc_id, 0) > 0
    )
    return dcg / idcg


def mrr_at_k(ranking: Ranking, qrels: Qrels, k: int) -> float:
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranking: Ranking, qrels: Qrels, k: int) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    found = relevant.intersection(ranking[:k])
    return len(found) / len(relevant)


def mean(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)
