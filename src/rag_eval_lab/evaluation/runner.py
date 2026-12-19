"""Evaluation runner: scores every retrieval strategy on a BEIR dataset."""

import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import BeirDataset
from rag_eval_lab.db.models import Chunk as ChunkRow
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.evaluation.metrics import mean, mrr_at_k, ndcg_at_k, recall_at_k
from rag_eval_lab.ingest import PROFILES, UnknownIndexError, chunk_document
from rag_eval_lab.retrieve.search import Strategy, search

ROWS: list[tuple[str, Strategy]] = [
    ("BM25 (pg_search)", "bm25"),
    ("ts_rank (Postgres FTS)", "ts_rank"),
    ("Dense (bge-small)", "dense"),
    ("Hybrid RRF", "hybrid_rrf"),
    ("Hybrid linear α=0.5", "hybrid_linear"),  # noqa: RUF001
]

# The ablation scores one strategy (the best one in v0.1.0) on each extra chunking profile.
ABLATION_STRATEGY: Strategy = "hybrid_linear"
ABLATION_INDEXES = ("fixed-128", "sentence-128")

TOP_K = 100


class IndexIncompleteError(RuntimeError):
    """Raised when the index does not hold every document of the dataset."""


@dataclass(frozen=True)
class RowResult:
    label: str
    strategy: Strategy
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_100: float
    # Query id -> nDCG@10, zero for queries with no relevant document retrieved.
    per_query_ndcg_at_10: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    dataset: str
    index_name: str
    rows: list[RowResult]
    n_queries: int
    embedder: str
    pg_search_version: str
    git_commit: str | None
    timestamp: str
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return asdict(self)


def _git_commit() -> str | None:
    """Short hash of HEAD, or None when git or the repository is unavailable."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


async def _check_index_complete(
    session: AsyncSession, index_name: str, dataset: BeirDataset
) -> None:
    profile = PROFILES.get(index_name)
    if profile is None:
        raise UnknownIndexError(f"unknown index {index_name!r}; available: {sorted(PROFILES)}")
    expected = len({doc.id for doc in dataset.corpus if chunk_document(doc, profile)})
    stored = (
        await session.execute(
            select(func.count(func.distinct(ChunkRow.doc_id))).where(
                ChunkRow.index_name == index_name
            )
        )
    ).scalar_one()
    if stored != expected:
        raise IndexIncompleteError(
            f"index {index_name!r} holds {stored} of {expected} documents; run `make index` first"
        )


async def evaluate(
    session: AsyncSession,
    dataset: BeirDataset,
    index_name: str,
    embedder: Embedder,
    dataset_name: str = "scifact",
    strategies: Sequence[tuple[str, Strategy]] | None = None,
) -> Report:
    """Score the `strategies` (default: every row in `ROWS`) over the queries of `dataset`.

    Queries are processed in id order so runs are deterministic. Each metric is the mean
    over the queries that have qrels, and the per-query nDCG@10 is kept on each row.

    Raises:
        IndexIncompleteError: if the index does not hold every corpus document.
        UnknownIndexError: if `index_name` has no chunking profile.
    """
    started = time.perf_counter()
    await _check_index_complete(session, index_name, dataset)

    query_ids = sorted(qid for qid in dataset.queries if qid in dataset.qrels)
    rows: list[RowResult] = []
    for label, strategy in ROWS if strategies is None else strategies:
        ndcg: dict[str, float] = {}
        mrr: list[float] = []
        recall: list[float] = []
        for query_id in query_ids:
            results = await search(
                session, index_name, dataset.queries[query_id], strategy, TOP_K, embedder
            )
            ranking = [r.doc_id for r in results]
            qrels = dataset.qrels[query_id]
            ndcg[query_id] = ndcg_at_k(ranking, qrels, 10)
            mrr.append(mrr_at_k(ranking, qrels, 10))
            recall.append(recall_at_k(ranking, qrels, 100))
        rows.append(RowResult(label, strategy, mean(ndcg.values()), mean(mrr), mean(recall), ndcg))

    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'pg_search'")
    )
    return Report(
        dataset=dataset_name,
        index_name=index_name,
        rows=rows,
        n_queries=len(query_ids),
        embedder=embedder.name,
        pg_search_version=version or "unknown",
        git_commit=_git_commit(),
        timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        duration_s=time.perf_counter() - started,
    )


def check_regression(report: Report, baseline: dict[str, float], tol: float = 0.01) -> list[str]:
    """Describe every row whose nDCG@10 fell below `baseline - tol` or has no baseline.

    Improvements never fail. An empty list means the report passes the gate.
    """
    problems: list[str] = []
    for row in report.rows:
        expected = baseline.get(row.strategy)
        if expected is None:
            problems.append(f"{row.strategy}: missing from baseline")
        elif row.ndcg_at_10 < expected - tol:
            problems.append(
                f"{row.strategy}: nDCG@10 {row.ndcg_at_10:.3f} < baseline {expected:.3f} - {tol:g}"
            )
    return problems


def check_ablation_regression(
    reports: Sequence[Report], baseline: dict[str, float], tol: float = 0.01
) -> list[str]:
    """Like `check_regression` for the ablation: one single-row report per extra index.

    `baseline` maps index name to the ablation strategy's nDCG@10. An index without a
    baseline entry is a problem, as is a drop of more than `tol`.
    """
    problems: list[str] = []
    for report in reports:
        expected = baseline.get(report.index_name)
        for row in report.rows:
            if expected is None:
                problems.append(f"ablation {report.index_name}: missing from baseline")
            elif row.ndcg_at_10 < expected - tol:
                problems.append(
                    f"ablation {report.index_name}: {row.strategy} nDCG@10 {row.ndcg_at_10:.3f} "
                    f"< baseline {expected:.3f} - {tol:g}"
                )
    return problems
