"""Reranker sweep: quality and latency of the cross-encoder at several settings.

Run it with ``python -m rag_eval_lab.evaluation.rerank_sweep``. The quality pass retrieves the
hybrid linear top 100 once, scores those candidates once per input length and derives nDCG@10
and MRR@10 for every rerank depth from the same scores. The latency pass times only the
cross-encoder call over a grid of threads and batch sizes. The functions that compute rows,
pick the default and render the page are pure.
"""

import argparse
import asyncio
import datetime
import gc
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from rag_eval_lab.datasets.beir import DATASETS, download_dataset, load_beir
from rag_eval_lab.db.session import make_engine, session_factory
from rag_eval_lab.embed import make_embedder
from rag_eval_lab.evaluation.metrics import Qrels, mean, mrr_at_k, ndcg_at_k
from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.rerank.fastembed import FastReranker
from rag_eval_lab.retrieve.fusion import Hit, rerank_prefix
from rag_eval_lab.retrieve.search import MAX_K, search
from rag_eval_lab.settings import get_settings

DEPTHS = (100, 50, 30, 20, 10)
# 512 is the model's own limit, so it is run with no explicit cap.
MODEL_MAX_LENGTH = 512
QUALITY_LENGTHS = (512, 256, 128)
LATENCY_LENGTHS = (512, 256)
# The default latency grid is small on purpose: every cell is minutes of CPU time. `None` is the
# runtime's own thread choice, the setting before the sweep. Wider grids go through the flags.
THREADS: tuple[int | None, ...] = (None, 6, 4)
BATCH_SIZES = (32, 64)
LATENCY_QUERIES = 20
DEFAULT_CHECKPOINTS = Path("evals/reports")
CHECKPOINT_VERSION = 1
# Two nDCG@10 values closer than this are treated as equal, and the cheaper one wins.
TOLERANCE = 0.005
# A thread count whose best p50 is this many times the best so far ends the grid for that length.
SKIP_FACTOR = 1.3

RerankerFactory = Callable[[int | None, int | None, int], Reranker]


@dataclass(frozen=True)
class Candidates:
    """The hybrid linear candidates of one query, best first, with the text each is scored on."""

    query_id: str
    query: str
    doc_ids: list[str]
    texts: list[str]


@dataclass(frozen=True)
class QualityRow:
    """nDCG@10 and MRR@10 at one input length and rerank depth; depth 0 is the hybrid order."""

    max_length: int | None
    depth: int
    ndcg_at_10: float
    mrr_at_10: float


@dataclass(frozen=True)
class LatencyCell:
    """Cross-encoder time per query for one configuration, in milliseconds."""

    max_length: int
    threads: int | None
    batch_size: int
    depth: int
    p50_ms: float
    p95_ms: float
    n_queries: int


@dataclass(frozen=True)
class Choice:
    """The configuration picked by `pick_default`."""

    max_length: int
    depth: int
    ndcg_at_10: float
    p50_ms: float


def thread_order(threads: Sequence[int | None]) -> list[int | None]:
    """The grid's thread settings without duplicates: the runtime default first, then largest first.

    The default stands for the runtime's own choice (all cores), so it counts as the largest.
    """
    numbers = sorted({t for t in threads if t is not None}, reverse=True)
    ordered: list[int | None] = [None] if None in threads else []
    return ordered + list(numbers)


def reranked_ids(doc_ids: Sequence[str], scores: Sequence[float], depth: int) -> list[str]:
    """`doc_ids` with the first `depth` reordered by `scores` and the rest kept in place.

    `scores` has one score per document; only the first `depth` of them are used.
    """
    hits = [Hit(doc_id, 0.0) for doc_id in doc_ids]
    return [h.doc_id for h in rerank_prefix(hits, scores[:depth], depth)]


def quality_at(
    candidates: Sequence[Candidates],
    qrels: Mapping[str, Qrels],
    scores: Sequence[Sequence[float]] | None,
    depth: int,
) -> tuple[float, float]:
    """Mean nDCG@10 and MRR@10 over the queries; `scores` is None for the hybrid order."""
    ndcg: list[float] = []
    mrr: list[float] = []
    for i, cand in enumerate(candidates):
        ranking = (
            list(cand.doc_ids) if scores is None else reranked_ids(cand.doc_ids, scores[i], depth)
        )
        ndcg.append(ndcg_at_k(ranking, qrels[cand.query_id], 10))
        mrr.append(mrr_at_k(ranking, qrels[cand.query_id], 10))
    return mean(ndcg), mean(mrr)


def quality_rows(
    candidates: Sequence[Candidates],
    qrels: Mapping[str, Qrels],
    scores_by_length: Mapping[int, Sequence[Sequence[float]]],
    depths: Sequence[int] = DEPTHS,
) -> list[QualityRow]:
    """The hybrid reference row, then one row per input length and depth."""
    ndcg, mrr = quality_at(candidates, qrels, None, 0)
    rows = [QualityRow(None, 0, ndcg, mrr)]
    for max_length, scores in scores_by_length.items():
        for depth in depths:
            ndcg, mrr = quality_at(candidates, qrels, scores, depth)
            rows.append(QualityRow(max_length, depth, ndcg, mrr))
    return rows


def summarize_ms(durations_ms: Sequence[float]) -> tuple[float, float]:
    """The p50 and p95 of the durations, with linear interpolation between ranks."""
    return float(np.percentile(durations_ms, 50)), float(np.percentile(durations_ms, 95))


def pick_default(
    rows: Sequence[QualityRow],
    p50_ms: Mapping[tuple[int, int], float],
    tolerance: float = TOLERANCE,
) -> Choice:
    """Pick the reranker configuration to use by default, by this rule.

    1. Take the reranked rows (an input length and a depth of at least 1); the hybrid
       reference is not a reranker setting.
    2. Keep those whose nDCG@10 is within `tolerance` (strictly less than) of the best one.
    3. Of those, take the lowest p50 latency, and on a tie the highest nDCG@10.

    `p50_ms` maps (input length, depth) to the measured cross-encoder p50.

    Raises:
        ValueError: if there is no reranked row, or one has no measured latency.
    """
    reranked = [r for r in rows if r.max_length is not None and r.depth >= 1]
    if not reranked:
        raise ValueError("no reranked row to choose from")
    best = max(r.ndcg_at_10 for r in reranked)
    near = [r for r in reranked if best - r.ndcg_at_10 < tolerance]
    missing = [(r.max_length, r.depth) for r in near if (r.max_length, r.depth) not in p50_ms]
    if missing:
        raise ValueError(f"no latency measured for {missing}")
    chosen = min(near, key=lambda r: (p50_ms[(r.max_length or 0, r.depth)], -r.ndcg_at_10))
    assert chosen.max_length is not None  # filtered above
    return Choice(
        chosen.max_length,
        chosen.depth,
        chosen.ndcg_at_10,
        p50_ms[(chosen.max_length, chosen.depth)],
    )


def best_cell(cells: Sequence[LatencyCell]) -> LatencyCell:
    """The cell with the lowest p50; the lowest p95, then the smaller batch, break ties."""
    return min(cells, key=lambda c: (c.p50_ms, c.p95_ms, c.batch_size))


def best_for(best: Mapping[int, LatencyCell], max_length: int) -> LatencyCell:
    """The best cell of the measured length closest to `max_length` (128 reuses 256)."""
    return best[min(best, key=lambda m: (abs(m - max_length), m))]


def should_stop_grid(best_here_ms: float, best_so_far_ms: float | None) -> bool:
    """Whether fewer threads are clearly dominated: this thread count lost to an earlier one."""
    return best_so_far_ms is not None and best_here_ms > SKIP_FACTOR * best_so_far_ms


def digest(*parts: object) -> str:
    """A short stable hash of JSON-serialisable parts."""
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def checkpoint_namespace(model: str, dataset: str, index: str, query_ids: Sequence[str]) -> str:
    """Identifies the inputs of a sweep: the model, the dataset, the index and the queries."""
    return digest(model, dataset, index, list(query_ids))


class Checkpoints:
    """JSON files that let an interrupted sweep resume, one per quality pass or latency cell.

    A file holds its key (namespace, kind and parameters) next to the data. It is reused only
    when the key matches, so a change of model, dataset, queries or setting never picks up a
    stale result. With `fresh` nothing is read, and results are still written.
    """

    def __init__(self, directory: Path | None, namespace: str, fresh: bool = False) -> None:
        self._directory = directory
        self._namespace = namespace
        self._fresh = fresh

    def _key(self, kind: str, params: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "version": CHECKPOINT_VERSION,
            "namespace": self._namespace,
            "kind": kind,
            "params": dict(params),
        }

    def path(self, kind: str, params: Mapping[str, Any]) -> Path | None:
        if self._directory is None:
            return None
        name = f"rerank-sweep-{self._namespace}-{kind}-{digest(dict(params))}.json"
        return self._directory / name

    def get(self, kind: str, params: Mapping[str, Any]) -> Any | None:
        """The saved data for this key; None when absent, for another key or unreadable."""
        path = self.path(kind, params)
        if self._fresh or path is None or not path.is_file():
            return None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(saved, dict) or saved.get("key") != self._key(kind, params):
            return None
        return saved.get("data")

    def put(self, kind: str, params: Mapping[str, Any], data: Any) -> None:
        path = self.path(kind, params)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"key": self._key(kind, params), "data": data}) + "\n"
        path.write_text(text, encoding="utf-8")


def _fmt_ms(value: float) -> str:
    return f"{value:,.0f}"


def _length(max_length: int | None) -> str:
    if max_length is None:
        return "none (hybrid linear)"
    return f"{max_length} (model limit)" if max_length == MODEL_MAX_LENGTH else str(max_length)


def _labels(threads: Sequence[int | None]) -> str:
    return ", ".join("default" if t is None else str(t) for t in threads)


def render_quality(rows: Sequence[QualityRow]) -> str:
    lines = [
        "| max_length | Depth | nDCG@10 | MRR@10 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {_length(r.max_length)} | {r.depth} | {r.ndcg_at_10:.3f} | {r.mrr_at_10:.3f} |"
        )
    return "\n".join(lines)


def render_grid(
    cells: Sequence[LatencyCell],
    max_length: int,
    threads: Sequence[int | None],
    skipped: set[int],
    batch_sizes: Sequence[int],
) -> str:
    """One table per input length: threads in rows, batch sizes in columns, `p50 / p95` in ms."""
    header = "| Threads | " + " | ".join(f"batch {b}" for b in batch_sizes) + " |"
    lines = [header, "| --- | " + " | ".join("---:" for _ in batch_sizes) + " |"]
    for t in threads:
        label = "default" if t is None else str(t)
        row = []
        for b in batch_sizes:
            match = [
                c
                for c in cells
                if (c.max_length, c.threads, c.batch_size, c.depth) == (max_length, t, b, 100)
            ]
            if match:
                row.append(f"{_fmt_ms(match[0].p50_ms)} / {_fmt_ms(match[0].p95_ms)}")
            else:
                row.append("skipped" if t in skipped else "-")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_depths(cells: Sequence[LatencyCell]) -> str:
    lines = [
        "| max_length | Threads | Batch | Depth | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cells:
        threads = "default" if c.threads is None else str(c.threads)
        lines.append(
            f"| {c.max_length} | {threads} | {c.batch_size} | {c.depth} | "
            f"{_fmt_ms(c.p50_ms)} | {_fmt_ms(c.p95_ms)} |"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class Setup:
    date: str
    commit: str
    hardware: str
    model: str
    fastembed: str
    index: str
    queries: int
    latency_queries: int
    cpus: int
    runtime_s: float
    threads: Sequence[int | None] = THREADS
    batch_sizes: Sequence[int] = BATCH_SIZES


def render_page(
    setup: Setup,
    quality: Sequence[QualityRow],
    grids: Mapping[int, tuple[list[LatencyCell], list[int | None], set[int]]],
    depth_cells: Sequence[LatencyCell],
    choice: Choice,
    best: Mapping[int, LatencyCell],
) -> str:
    """The markdown page, ending with a newline."""
    reference = quality[0]
    chosen = best_for(best, choice.max_length)
    reranked = [r for r in quality if r.max_length is not None]
    top = max(reranked, key=lambda r: r.ndcg_at_10)
    verdict = (
        f"The best reranked row reaches nDCG@10 {top.ndcg_at_10:.3f} (max_length "
        f"{_length(top.max_length)}, depth {top.depth}), "
        + (
            f"above the hybrid linear reference of {reference.ndcg_at_10:.3f}."
            if top.ndcg_at_10 > reference.ndcg_at_10
            else f"not above the hybrid linear reference of {reference.ndcg_at_10:.3f}: the "
            "reranker does not improve the ranking at any tested setting."
        )
    )
    out = [
        "<!-- Generated by `make rerank-sweep`. Do not edit by hand. -->",
        "",
        "# Reranker latency and quality sweep",
        "",
        "How the cross-encoder's input length, rerank depth, threads and batch size trade "
        "ranking quality against time. The latency numbers are indicative: one machine, one "
        "run, and not part of the CI gate. The quality numbers are deterministic given the "
        "model and the index.",
        "",
        "## Setup",
        "",
        f"- **Date:** {setup.date}",
        f"- **Commit:** `{setup.commit}`",
        f"- **Hardware:** {setup.hardware}",
        f"- **Reranker:** `{setup.model}@fastembed-{setup.fastembed}`, CPU only",
        f"- **Corpus:** SciFact, index `{setup.index}`; {setup.queries} test queries for "
        f"quality, the first {setup.latency_queries} by id for latency",
        f"- **CPU threads available:** {setup.cpus}",
        f"- **Latency grid:** threads {_labels(setup.threads)} by batch size "
        f"{', '.join(str(b) for b in setup.batch_sizes)}, {setup.latency_queries} queries "
        "per cell",
        f"- **Sweep run time:** {setup.runtime_s / 60:.1f} min",
        "",
        "## Quality",
        "",
        "nDCG@10 and MRR@10 over the hybrid linear top 100, reranking only the first `depth` "
        "candidates and keeping the rest in hybrid order. Depth 0 is the hybrid linear "
        "ranking itself.",
        "",
        render_quality(quality),
        "",
        verdict,
        "",
        "## Latency grid",
        "",
        f"Cross-encoder time for 100 candidates per query, `p50 / p95` in milliseconds over "
        f"{setup.latency_queries} queries, after one untimed warm-up call. `default` is "
        "`threads=None`, which leaves the choice to the runtime, as before this sweep.",
    ]
    for max_length, (cells, threads, skipped) in grids.items():
        out += [
            "",
            f"### max_length {max_length}",
            "",
            render_grid(cells, max_length, threads, skipped, setup.batch_sizes),
        ]
        if skipped:
            out += [
                "",
                "Skipped as dominated (more threads were already clearly faster): "
                + ", ".join(str(t) for t in sorted(skipped, reverse=True))
                + " threads.",
            ]
    out += [
        "",
        "## Latency by depth",
        "",
        "The best grid cell of each length (lowest p50 at depth 100) timed at each rerank "
        "depth, on the same queries. Length 128 is not part of the grid and reuses the "
        "settings of 256, the closest measured length.",
        "",
        render_depths(depth_cells),
        "",
        "## Selected default",
        "",
        f"max_length {choice.max_length}, depth {choice.depth}, threads {chosen.threads}, "
        f"batch {chosen.batch_size}: nDCG@10 {choice.ndcg_at_10:.3f}, cross-encoder p50 "
        f"{_fmt_ms(choice.p50_ms)} ms.",
        "",
        "## Method",
        "",
        "- **Candidates.** The hybrid linear (alpha 0.5) top 100 documents of every test query "
        "are retrieved once. Each document is scored on its best chunk, as in "
        "`hybrid_linear_rerank`.",
        "- **Quality.** The 100 candidates are scored once per `max_length`; the table for "
        "each depth reorders the first `depth` candidates by those scores and keeps the rest "
        "in hybrid order, so one scoring pass serves all depths. `max_length` caps the "
        "tokens of the (query, text) pair; 512 is the model's own limit. Metrics reuse "
        "`evaluation.metrics`.",
        "- **Latency.** Only the cross-encoder call is timed, per query, on the first "
        f"{setup.latency_queries} queries by id, one query at a time, after one untimed "
        "warm-up call. Percentiles use linear interpolation between closest ranks. A "
        "configuration builds a fresh model session, because the thread count is fixed when "
        "the model loads.",
        "- **Grid size.** The default grid is small (threads "
        f"{_labels(setup.threads)}, batch sizes {', '.join(str(b) for b in setup.batch_sizes)}, "
        f"{setup.latency_queries} queries per cell, two input lengths) because every cell "
        "costs minutes of CPU time on a laptop, and a latency number is only meaningful on an "
        "otherwise idle machine: with other processes running or memory pressure the same "
        "configuration can take almost twice as long. `--threads`, `--batch-sizes` and "
        "`--latency-queries` widen it.",
        "- **Resuming.** Each quality pass and each latency cell is saved as it finishes and "
        "reused by a later run with the same model, dataset, index and queries "
        "(`--fresh` ignores them), so an interrupted sweep continues instead of starting "
        "over.",
        "- **Grid pruning.** The default setting runs first, then thread counts from the largest "
        "down. When the best p50 of a "
        f"thread count is more than {SKIP_FACTOR:g} times the best so far for that length, "
        "the smaller counts are skipped and listed above.",
        "- **Selection rule.** Among the reranked rows (depth 1 or more), keep those whose "
        f"nDCG@10 is within {TOLERANCE:g} (strictly less) of the best one; of these, take the "
        "one with the lowest cross-encoder p50 from the depth table, and on a tie the "
        "highest nDCG@10. The thread count and batch size come from the best grid cell of "
        "that input length. The hybrid linear reference is not a reranker setting and is not "
        "a candidate.",
        "",
        "## How to reproduce",
        "",
        "With the SciFact index built (`make index`), and nothing else running, since the "
        "sweep is CPU and memory heavy:",
        "",
        "```bash",
        "make rerank-sweep SWEEP_ARGS='--hardware \"<your hardware>\"'",
        "```",
        "",
    ]
    return "\n".join(out)


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _threads(value: str) -> int | None:
    return None if value == "default" else _positive(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval_lab.evaluation.rerank_sweep",
        description="Sweep the reranker's input length, depth, threads and batch size.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=sorted(DATASETS), help="BEIR dataset to download")
    source.add_argument("--dataset-path", type=Path, help="local BEIR directory")
    parser.add_argument("--index", default="fixed-256", help="index (chunking profile) name")
    parser.add_argument("--output", type=Path, help="write the markdown page here")
    parser.add_argument("--hardware", help="hardware of the run; required with --output")
    parser.add_argument(
        "--max-queries", type=_positive, help="quality pass over the first N queries only"
    )
    parser.add_argument(
        "--latency-queries",
        type=_positive,
        default=LATENCY_QUERIES,
        help=f"queries timed per cell (default {LATENCY_QUERIES})",
    )
    parser.add_argument(
        "--threads",
        nargs="+",
        type=_threads,
        default=list(THREADS),
        metavar="N",
        help="thread settings of the latency grid: integers or 'default' (the runtime's choice)",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=_positive,
        default=list(BATCH_SIZES),
        metavar="N",
        help="batch sizes of the latency grid",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS,
        help="where finished passes and cells are saved so that a sweep can resume",
    )
    parser.add_argument("--fresh", action="store_true", help="ignore saved checkpoints")
    return parser


async def _retrieve(
    args: argparse.Namespace, dataset_queries: Mapping[str, str], query_ids: Sequence[str]
) -> list[Candidates]:
    settings = get_settings()
    embedder = make_embedder(settings)
    engine = make_engine(settings.database_url)
    found: list[Candidates] = []
    try:
        async with session_factory(engine)() as session:
            for query_id in query_ids:
                results = await search(
                    session,
                    args.index,
                    dataset_queries[query_id],
                    "hybrid_linear",
                    MAX_K,
                    embedder,
                    candidates=settings.candidates,
                )
                found.append(
                    Candidates(
                        query_id,
                        dataset_queries[query_id],
                        [r.doc_id for r in results],
                        [r.snippet for r in results],
                    )
                )
    finally:
        await engine.dispose()
    return found


def _score_all(reranker: Reranker, candidates: Sequence[Candidates]) -> list[list[float]]:
    reranker.rerank("warm up", ["warm up"])  # loads a lazy model
    scores: list[list[float]] = []
    for i, cand in enumerate(candidates, start=1):
        scores.append(reranker.rerank(cand.query, cand.texts))
        if i % 50 == 0:
            print(f"  scored {i}/{len(candidates)} queries", flush=True)
    return scores


def _time_cell(
    reranker: Reranker,
    candidates: Sequence[Candidates],
    max_length: int,
    threads: int | None,
    batch_size: int,
    depth: int,
    store: Checkpoints | None = None,
) -> LatencyCell:
    """Time the cross-encoder on the first `depth` candidates of each query, after a warm-up.

    A cell already in `store` is returned without timing anything.
    """
    params = {
        "max_length": max_length,
        "threads": threads,
        "batch_size": batch_size,
        "depth": depth,
        "queries": digest([c.query_id for c in candidates]),
    }
    if store is not None:
        saved = store.get("latency", params)
        if saved is not None:
            return LatencyCell(**saved)
    reranker.rerank(candidates[0].query, candidates[0].texts[:depth])
    durations: list[float] = []
    for cand in candidates:
        texts = cand.texts[:depth]
        started = time.perf_counter()
        reranker.rerank(cand.query, texts)
        durations.append((time.perf_counter() - started) * 1000)
    p50, p95 = summarize_ms(durations)
    cell = LatencyCell(max_length, threads, batch_size, depth, p50, p95, len(durations))
    if store is not None:
        store.put("latency", params, asdict(cell))
    return cell


def _latency_grid(
    factory: RerankerFactory,
    candidates: Sequence[Candidates],
    max_length: int,
    threads: Sequence[int | None],
    batch_sizes: Sequence[int],
    store: Checkpoints | None = None,
) -> tuple[list[LatencyCell], list[int | None], set[int]]:
    """Run the threads by batch grid for one length; return its cells, rows and skipped threads."""
    limit = None if max_length == MODEL_MAX_LENGTH else max_length
    cells: list[LatencyCell] = []
    rows = thread_order(threads)
    skipped: set[int] = set()
    best_so_far: float | None = None
    for i, setting in enumerate(rows):
        here: list[LatencyCell] = []
        for batch in batch_sizes:
            reranker = factory(setting, limit, batch)
            cell = _time_cell(reranker, candidates, max_length, setting, batch, 100, store)
            here.append(cell)
            label = "default" if setting is None else setting
            print(
                f"  max_length {max_length} threads {label} batch {batch}: "
                f"p50 {cell.p50_ms:.0f} ms, p95 {cell.p95_ms:.0f} ms",
                flush=True,
            )
            del reranker
            gc.collect()
        cells += here
        best_here = best_cell(here).p50_ms
        if should_stop_grid(best_here, best_so_far):
            skipped = {t for t in rows[i + 1 :] if t is not None}
            break
        best_so_far = best_here if best_so_far is None else min(best_so_far, best_here)
    return cells, rows, skipped


def _make_factory(model: str) -> RerankerFactory:
    def factory(threads: int | None, max_length: int | None, batch_size: int) -> Reranker:
        return FastReranker(model, threads=threads, batch_size=batch_size, max_length=max_length)

    return factory


def run_sweep(
    factory: RerankerFactory,
    candidates: Sequence[Candidates],
    qrels: Mapping[str, Qrels],
    latency_queries: int,
    threads: Sequence[int | None] = THREADS,
    batch_sizes: Sequence[int] = BATCH_SIZES,
    store: Checkpoints | None = None,
) -> tuple[
    list[QualityRow],
    dict[int, tuple[list[LatencyCell], list[int | None], set[int]]],
    list[LatencyCell],
    Choice,
    dict[int, LatencyCell],
]:
    """Run both passes; return the quality rows, grids, depth cells, the choice and best cells.

    Finished quality passes and latency cells are read from and written to `store`.
    """
    scores_by_length: dict[int, list[list[float]]] = {}
    for max_length in QUALITY_LENGTHS:
        params = {"max_length": max_length, "queries": digest([c.query_id for c in candidates])}
        saved = store.get("quality", params) if store is not None else None
        if saved is not None:
            print(f"quality: max_length {max_length} (checkpoint)", flush=True)
            scores_by_length[max_length] = saved
            continue
        print(f"quality: max_length {max_length}", flush=True)
        limit = None if max_length == MODEL_MAX_LENGTH else max_length
        scores_by_length[max_length] = _score_all(factory(None, limit, 64), candidates)
        if store is not None:
            store.put("quality", params, scores_by_length[max_length])
        gc.collect()
    quality = quality_rows(candidates, qrels, scores_by_length)

    sample = sorted(candidates, key=lambda c: c.query_id)[:latency_queries]
    grids: dict[int, tuple[list[LatencyCell], list[int | None], set[int]]] = {}
    best: dict[int, LatencyCell] = {}
    for max_length in LATENCY_LENGTHS:
        print(f"latency grid: max_length {max_length}", flush=True)
        grids[max_length] = _latency_grid(factory, sample, max_length, threads, batch_sizes, store)
        best[max_length] = best_cell(grids[max_length][0])

    depth_cells: list[LatencyCell] = []
    p50: dict[tuple[int, int], float] = {}
    for max_length in QUALITY_LENGTHS:
        # 128 is not part of the grid: it reuses the best cell of the closest measured length.
        source = best_for(best, max_length)
        limit = None if max_length == MODEL_MAX_LENGTH else max_length
        print(f"latency by depth: max_length {max_length}", flush=True)
        reranker = factory(source.threads, limit, source.batch_size)
        for depth in DEPTHS:
            cell = _time_cell(
                reranker, sample, max_length, source.threads, source.batch_size, depth, store
            )
            depth_cells.append(cell)
            p50[(max_length, depth)] = cell.p50_ms
        del reranker
        gc.collect()
    return quality, grids, depth_cells, pick_default(quality, p50), best


def _tolerate_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerate_console_encoding()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.output is not None and not args.hardware:
        parser.error("--output needs --hardware: the page must declare the hardware")
    started = time.perf_counter()
    settings = get_settings()
    try:
        name = args.dataset or "scifact"
        path = args.dataset_path or download_dataset(name, settings.data_dir)
        dataset = load_beir(path)
        query_ids = sorted(q for q in dataset.queries if q in dataset.qrels)[: args.max_queries]
        if not query_ids:
            print("error: the dataset has no queries with qrels", file=sys.stderr)
            return 2
        candidates = asyncio.run(_retrieve(args, dataset.queries, query_ids))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    gc.collect()

    cpus = os.cpu_count() or 1
    namespace = checkpoint_namespace(
        f"{settings.reranker_model}@fastembed-{version('fastembed')}",
        name,
        args.index,
        [c.query_id for c in candidates],
    )
    store = Checkpoints(args.checkpoint_dir, namespace, fresh=args.fresh)
    quality, grids, depth_cells, choice, best = run_sweep(
        _make_factory(settings.reranker_model),
        candidates,
        dataset.qrels,
        args.latency_queries,
        args.threads,
        args.batch_sizes,
        store,
    )
    runtime = time.perf_counter() - started
    chosen = best_for(best, choice.max_length)
    print(
        f"\nselected: max_length {choice.max_length}, depth {choice.depth}, threads "
        f"{chosen.threads}, batch {chosen.batch_size} "
        f"(nDCG@10 {choice.ndcg_at_10:.3f}, p50 {choice.p50_ms:.0f} ms); run time {runtime:.0f} s"
    )
    if args.output is not None:
        setup = Setup(
            date=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"),
            commit=_git_commit(),
            hardware=args.hardware,
            model=settings.reranker_model,
            fastembed=version("fastembed"),
            index=args.index,
            queries=len(candidates),
            latency_queries=min(args.latency_queries, len(candidates)),
            cpus=cpus,
            runtime_s=runtime,
            threads=thread_order(args.threads),
            batch_sizes=args.batch_sizes,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            render_page(setup, quality, grids, depth_cells, choice, best), encoding="utf-8"
        )
        print(f"wrote {args.output} on {platform.platform()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
