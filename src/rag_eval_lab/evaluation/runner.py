"""Evaluation runner: scores every retrieval strategy on a BEIR dataset."""

import asyncio
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.answer import EXTRACTORS, make_extractor
from rag_eval_lab.answer.service import answer
from rag_eval_lab.datasets.beir import BeirDataset
from rag_eval_lab.db.models import Chunk as ChunkRow
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.evaluation.answers import citation_valid, score_answer
from rag_eval_lab.evaluation.metrics import mean, mrr_at_k, ndcg_at_k, recall_at_k
from rag_eval_lab.ingest import PROFILES, UnknownIndexError, chunk_document
from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.retrieve.search import RERANK_DEPTH, Strategy, search

ROWS: list[tuple[str, Strategy]] = [
    ("BM25 (pg_search)", "bm25"),
    ("ts_rank (Postgres FTS)", "ts_rank"),
    ("Dense (bge-small)", "dense"),
    ("Hybrid RRF", "hybrid_rrf"),
    ("Hybrid linear α=0.5", "hybrid_linear"),  # noqa: RUF001
    ("Hybrid linear + reranker (MiniLM-L6)", "hybrid_linear_rerank"),
]

# The ablation scores one strategy (the best one in v0.1.0) on each extra chunking profile.
ABLATION_STRATEGY: Strategy = "hybrid_linear"
ABLATION_INDEXES = ("fixed-128", "sentence-128")

TOP_K = 100

# The answer evaluation: the best retrieval without a reranker, the API defaults for the rest.
ANSWER_STRATEGY: Strategy = "hybrid_linear"
ANSWER_K_DOCS = 5
ANSWER_MAX_SENTENCES = 3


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
class LatencyStats:
    """Wall time of the cross-encoder step per query, in milliseconds."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    n_queries: int


@dataclass(frozen=True)
class AnswerRow:
    """The scores of one extractor, averaged over the queries that have evidence."""

    extractor: str
    precision: float
    recall: float
    f1: float
    evidence_hit: float
    # Share of the answers whose citations all point into a retrieved document and quote it.
    citation_validity: float
    # Query id -> F1 of its answer.
    per_query_f1: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AnswerReport:
    """The answer evaluation: one row per extractor over `n_queries` queries with evidence."""

    rows: list[AnswerRow]
    n_queries: int
    # Share of those queries with an evidence sentence in a document of the top `k_docs`; no
    # extractor can score an evidence hit above it.
    retrieval_ceiling: float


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
    # Set only when a reranked strategy was scored. Never part of the regression gate.
    reranker: str | None = None
    rerank_depth: int | None = None
    rerank_latency: LatencyStats | None = None
    # Set by the CLI after `evaluate_answers`; part of the regression gate and the results page.
    answers: AnswerReport | None = None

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


class _TimedReranker:
    """Wraps a reranker and records the wall time of each `rerank` call."""

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self.name = inner.name
        self.durations_ms: list[float] = []

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        started = time.perf_counter()
        scores = self._inner.rerank(query, texts)
        self.durations_ms.append((time.perf_counter() - started) * 1000)
        return scores


def _latency_stats(durations_ms: Sequence[float]) -> LatencyStats:
    return LatencyStats(
        mean_ms=float(np.mean(durations_ms)),
        p50_ms=float(np.percentile(durations_ms, 50)),
        p95_ms=float(np.percentile(durations_ms, 95)),
        n_queries=len(durations_ms),
    )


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
    reranker: Reranker,
    dataset_name: str = "scifact",
    strategies: Sequence[tuple[str, Strategy]] | None = None,
    rerank_depth: int = RERANK_DEPTH,
    rerank_detail: str | None = None,
) -> Report:
    """Score the `strategies` (default: every row in `ROWS`) over the queries of `dataset`.

    Queries are processed in id order so runs are deterministic. Each metric is the mean
    over the queries that have qrels, and the per-query nDCG@10 is kept on each row. When a
    reranked strategy is scored, the wall time of the `reranker` calls is summarised in
    `Report.rerank_latency`, after one untimed call that loads the model. The reranker
    reorders the top `rerank_depth` documents of the hybrid linear ranking.
    `rerank_detail` (for example "top 10, 256 tokens") is added to the reranked row's label.

    Raises:
        IndexIncompleteError: if the index does not hold every corpus document.
        UnknownIndexError: if `index_name` has no chunking profile.
    """
    started = time.perf_counter()
    await _check_index_complete(session, index_name, dataset)

    query_ids = sorted(qid for qid in dataset.queries if qid in dataset.qrels)
    selected = ROWS if strategies is None else strategies
    timed = _TimedReranker(reranker)
    if any(strategy == "hybrid_linear_rerank" for _, strategy in selected):
        await asyncio.to_thread(reranker.rerank, "warm up", ["warm up"])  # loads a lazy model
    rows: list[RowResult] = []
    for label, strategy in selected:
        ndcg: dict[str, float] = {}
        mrr: list[float] = []
        recall: list[float] = []
        for query_id in query_ids:
            results = await search(
                session,
                index_name,
                dataset.queries[query_id],
                strategy,
                TOP_K,
                embedder,
                reranker=timed,
                rerank_depth=rerank_depth,
            )
            ranking = [r.doc_id for r in results]
            qrels = dataset.qrels[query_id]
            ndcg[query_id] = ndcg_at_k(ranking, qrels, 10)
            mrr.append(mrr_at_k(ranking, qrels, 10))
            recall.append(recall_at_k(ranking, qrels, 100))
        if rerank_detail and strategy == "hybrid_linear_rerank":
            label = label.removesuffix(")") + f", {rerank_detail})"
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
        reranker=reranker.name if timed.durations_ms else None,
        rerank_depth=rerank_depth if timed.durations_ms else None,
        rerank_latency=_latency_stats(timed.durations_ms) if timed.durations_ms else None,
    )


async def evaluate_answers(
    session: AsyncSession,
    dataset: BeirDataset,
    evidence: dict[str, set[tuple[str, int]]],
    spans: dict[str, list[tuple[int, int]]],
    index_name: str,
    embedder: Embedder,
) -> AnswerReport:
    """Answer every query that has evidence with each extractor and score the answers.

    Each answer cites at most `ANSWER_MAX_SENTENCES` sentences of the top `ANSWER_K_DOCS`
    documents of `ANSWER_STRATEGY`. `spans` holds the sentence intervals of the original
    abstracts (see `load_sentence_spans`) and `evidence` the annotated sentences per query.
    Queries are processed in id order, so a run is deterministic. Queries without evidence
    are left out.

    Raises:
        DocumentTextMissingError: if the index does not store the document text.
        UnknownIndexError: if `index_name` is not an index.
    """
    query_ids = sorted(qid for qid in evidence if qid in dataset.queries)
    texts = {doc.id: doc.text for doc in dataset.corpus}
    rows: list[AnswerRow] = []
    ceiling = 0.0
    for position, name in enumerate(EXTRACTORS):
        extractor = make_extractor(name, embedder)
        per_query: dict[str, float] = {}
        precision: list[float] = []
        recall: list[float] = []
        hit: list[float] = []
        valid: list[float] = []
        reachable = 0
        for query_id in query_ids:
            extracted, retrieved = await answer(
                session,
                index_name,
                dataset.queries[query_id],
                ANSWER_STRATEGY,
                ANSWER_K_DOCS,
                ANSWER_MAX_SENTENCES,
                extractor,
                embedder,
                None,
            )
            scores = score_answer(extracted, evidence[query_id], spans)
            per_query[query_id] = scores.f1
            precision.append(scores.precision)
            recall.append(scores.recall)
            hit.append(scores.evidence_hit)
            valid.append(float(citation_valid(extracted, retrieved, texts)))
            reachable += bool({doc_id for doc_id, _ in evidence[query_id]} & set(retrieved))
        if position == 0:  # every extractor reads the same retrieved documents
            ceiling = reachable / len(query_ids) if query_ids else 0.0
        rows.append(
            AnswerRow(
                name,
                mean(precision),
                mean(recall),
                mean(per_query.values()),
                mean(hit),
                mean(valid),
                per_query,
            )
        )
    return AnswerReport(rows, len(query_ids), ceiling)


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


def check_answer_regression(
    answers: AnswerReport, baseline: dict[str, float], tol: float = 0.01
) -> list[str]:
    """Like `check_regression` for the answers: F1 per extractor against its baseline."""
    problems: list[str] = []
    for row in answers.rows:
        expected = baseline.get(row.extractor)
        if expected is None:
            problems.append(f"answer {row.extractor}: missing from baseline")
        elif row.f1 < expected - tol:
            problems.append(
                f"answer {row.extractor}: F1 {row.f1:.3f} < baseline {expected:.3f} - {tol:g}"
            )
    return problems
