"""Command line entry point: ``python -m rag_eval_lab.evaluation``."""

import argparse
import asyncio
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_eval_lab.datasets.beir import (
    DATASETS,
    BeirDataset,
    ChecksumError,
    download_dataset,
    load_beir,
)
from rag_eval_lab.db.session import make_engine, session_factory
from rag_eval_lab.embed import make_embedder
from rag_eval_lab.evaluation.report import TOLERANCE, baseline_from_report, render_markdown
from rag_eval_lab.evaluation.runner import (
    ABLATION_INDEXES,
    ABLATION_STRATEGY,
    ROWS,
    IndexIncompleteError,
    Report,
    check_ablation_regression,
    check_regression,
    evaluate,
)
from rag_eval_lab.ingest import UnknownIndexError, ingest
from rag_eval_lab.rerank import make_reranker
from rag_eval_lab.settings import get_settings

DEFAULT_RESULTS = Path("docs/results.md")
DEFAULT_BASELINE = Path("evals/baseline.json")
DEFAULT_REPORTS = Path("evals/reports")


class BaselineError(Exception):
    """Raised when the baseline is missing or was made for a different run."""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.evaluation")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=sorted(DATASETS), help="BEIR dataset to download")
    source.add_argument("--dataset-path", type=Path, help="local BEIR directory")
    parser.add_argument("--index", default="fixed-256", help="index (chunking profile) name")
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="skip the chunking ablation (ingest and eval); incompatible with the writing flags",
    )
    parser.add_argument("--ingest", action="store_true", help="ingest the corpus first")
    parser.add_argument("--ingest-only", action="store_true", help="ingest and exit")
    parser.add_argument(
        "--write-results", nargs="?", const=DEFAULT_RESULTS, type=Path, metavar="PATH"
    )
    parser.add_argument(
        "--update-baseline", nargs="?", const=DEFAULT_BASELINE, type=Path, metavar="PATH"
    )
    parser.add_argument("--check", action="store_true", help="fail on regression vs the baseline")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    return parser


def _load_dataset(args: argparse.Namespace) -> tuple[str, BeirDataset]:
    if args.dataset_path is not None:
        path: Path = args.dataset_path
        return path.name, load_beir(path)
    name: str = args.dataset or "scifact"
    return name, load_beir(download_dataset(name, get_settings().data_dir))


def _ablation_indexes(args: argparse.Namespace) -> list[str]:
    """Ablation indexes to ingest and evaluate: none with `--no-ablation`, never the main one."""
    if args.no_ablation:
        return []
    return [name for name in ABLATION_INDEXES if name != args.index]


def _save_report(report: Report, reports_dir: Path, name: str) -> None:
    stamp = report.timestamp.replace(":", "-")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{stamp}-{name}.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _read_baseline(path: Path, report: Report) -> tuple[dict[str, float], dict[str, float]]:
    """Return the baseline nDCG@10 per strategy and per ablation index."""
    if not path.is_file():
        raise BaselineError(f"baseline not found: {path} (create it with --update-baseline)")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, actual in (
        ("dataset", report.dataset),
        ("index", report.index_name),
        ("embedder", report.embedder),
        ("reranker", report.reranker),
    ):
        if data.get(key) != actual:
            raise BaselineError(
                f"baseline {key} {data.get(key)!r} does not match this run ({actual!r}); "
                "regenerate it with --update-baseline"
            )
    rows = {str(k): float(v) for k, v in data["rows"].items()}
    ablation = {str(k): float(v) for k, v in data.get("ablation", {}).items()}
    return rows, ablation


async def _run(args: argparse.Namespace) -> int:
    dataset_name, dataset = _load_dataset(args)
    settings = get_settings()
    embedder = make_embedder(settings)
    reranker = make_reranker(settings)
    ablation_indexes = _ablation_indexes(args)
    engine = make_engine(settings.database_url)
    try:
        async with session_factory(engine)() as session:
            if args.ingest or args.ingest_only:
                for index_name in [args.index, *ablation_indexes]:
                    result = await ingest(session, index_name, dataset.corpus, embedder)
                    print(
                        f"{index_name}: ingested={result.ingested} skipped={result.skipped} "
                        f"replaced={result.replaced} backfilled={result.backfilled}"
                    )
                if args.ingest_only:
                    return 0
            report = await evaluate(session, dataset, args.index, embedder, reranker, dataset_name)
            ablation = [
                await evaluate(
                    session,
                    dataset,
                    index_name,
                    embedder,
                    reranker,
                    dataset_name,
                    strategies=[row for row in ROWS if row[1] == ABLATION_STRATEGY],
                )
                for index_name in ablation_indexes
            ]
    finally:
        await engine.dispose()

    _save_report(report, args.reports_dir, dataset_name)
    for extra in ablation:
        _save_report(extra, args.reports_dir, f"{dataset_name}-{extra.index_name}")
    markdown = render_markdown(report, ablation)
    print(markdown)
    if args.write_results is not None:
        args.write_results.parent.mkdir(parents=True, exist_ok=True)
        args.write_results.write_text(markdown, encoding="utf-8")
    if args.update_baseline is not None:
        args.update_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.update_baseline.write_text(
            json.dumps(baseline_from_report(report, ablation), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.check:
        baseline, ablation_baseline = _read_baseline(args.baseline, report)
        problems = check_regression(report, baseline, TOLERANCE)
        problems += check_ablation_regression(ablation, ablation_baseline, TOLERANCE)
        for message in problems:
            print(f"regression: {message}", file=sys.stderr)
        return 1 if problems else 0
    return 0


def _tolerate_console_encoding() -> None:
    """Degrade characters the console cannot encode instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerate_console_encoding()
    args = _build_parser().parse_args(argv)
    if args.update_baseline is not None and args.check:
        print("error: --update-baseline and --check cannot be combined", file=sys.stderr)
        return 2
    if args.no_ablation and (args.update_baseline is not None or args.write_results is not None):
        print(
            "error: --no-ablation cannot be combined with --update-baseline or --write-results",
            file=sys.stderr,
        )
        return 2
    try:
        return asyncio.run(_run(args))
    except (
        BaselineError,
        IndexIncompleteError,
        UnknownIndexError,
        ChecksumError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
