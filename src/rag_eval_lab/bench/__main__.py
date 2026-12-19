"""Command line entry point: ``python -m rag_eval_lab.bench``."""

import argparse
import asyncio
import datetime
import io
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast, get_args

import httpx

from rag_eval_lab.bench.report import Section, Setup, render_markdown, render_table
from rag_eval_lab.bench.runner import RERANK_STRATEGIES, run_benchmark
from rag_eval_lab.datasets.beir import DATASETS, download_dataset, load_beir
from rag_eval_lab.retrieve.search import MAX_K, Strategy
from rag_eval_lab.settings import get_settings

DEFAULT_URL = "http://localhost:8000"
DEFAULT_OUTPUT = Path("docs/benchmarks.md")
NOT_DECLARED = "not declared"
STRATEGIES: tuple[str, ...] = get_args(Strategy)
READINESS_TIMEOUT_S = 5.0
REQUEST_TIMEOUT_S = 120.0


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {number}")
        return number

    return parse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval_lab.bench",
        description="Time POST /search per strategy against a running API.",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="base URL of the API")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=sorted(DATASETS), help="BEIR dataset to download")
    source.add_argument("--dataset-path", type=Path, help="local BEIR directory")
    parser.add_argument("--index", default="fixed-256", help="index (chunking profile) name")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
        metavar="STRATEGY",
        help=f"strategies to measure (default: all of {', '.join(STRATEGIES)})",
    )
    parser.add_argument(
        "--requests", type=_int_at_least(1), default=100, help="measured requests per strategy"
    )
    parser.add_argument(
        "--rerank-requests",
        type=_int_at_least(1),
        default=30,
        help="measured requests for the reranked strategy, which is far slower",
    )
    parser.add_argument("--concurrency", type=_int_at_least(1), default=1)
    parser.add_argument(
        "--extra-concurrency",
        type=_int_at_least(1),
        help="also measure the strategies without a reranker at this concurrency (second table)",
    )
    parser.add_argument(
        "--warmup", type=_int_at_least(0), default=5, help="unmeasured requests per strategy"
    )
    parser.add_argument(
        "--k", type=_int_at_least(1), default=10, help=f"results per query (<= {MAX_K})"
    )
    parser.add_argument("--output", type=Path, help="write the markdown page here")
    parser.add_argument("--hardware", help="hardware of the run; required with --output")
    parser.add_argument("--corpus", default=NOT_DECLARED, help="corpus and index, as free text")
    parser.add_argument("--target", help="what the URL points to, as free text")
    parser.add_argument("--commit", help="commit under test (default: git HEAD)")
    return parser


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def _load_queries(args: argparse.Namespace) -> list[str]:
    """The dataset's test queries, in file order."""
    if args.dataset_path is not None:
        path: Path = args.dataset_path
    else:
        path = download_dataset(args.dataset or "scifact", get_settings().data_dir)
    return list(load_beir(path).queries.values())


async def _check_ready(client: httpx.AsyncClient) -> None:
    try:
        response = await client.get("/readyz", timeout=READINESS_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise ConnectionError(f"API not reachable at {client.base_url}: {exc!r}") from None
    if not response.is_success:
        raise ConnectionError(
            f"API at {client.base_url} is not ready (HTTP {response.status_code})"
        )


async def _measure(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    queries: list[str],
    strategies: list[Strategy],
    concurrency: int,
) -> Section:
    stats = await run_benchmark(
        client,
        queries,
        strategies,
        index=args.index,
        k=args.k,
        requests=args.requests,
        rerank_requests=args.rerank_requests,
        warmup=args.warmup,
        concurrency=concurrency,
    )
    return Section(concurrency, stats)


async def _run(args: argparse.Namespace, queries: list[str]) -> list[Section]:
    strategies = cast("list[Strategy]", args.strategies)
    async with httpx.AsyncClient(base_url=args.url, timeout=REQUEST_TIMEOUT_S) as client:
        await _check_ready(client)
        sections = [await _measure(client, args, queries, strategies, args.concurrency)]
        if args.extra_concurrency is not None:
            fast = [s for s in strategies if s not in RERANK_STRATEGIES]
            sections.append(await _measure(client, args, queries, fast, args.extra_concurrency))
    return sections


def _tolerate_console_encoding() -> None:
    """Degrade characters the console cannot encode instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerate_console_encoding()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.k > MAX_K:
        parser.error(f"--k must be at most {MAX_K}, got {args.k}")
    if args.output is not None and not args.hardware:
        parser.error("--output needs --hardware: the page must declare the hardware")
    try:
        queries = _load_queries(args)
        if not queries:
            print("error: the dataset has no queries", file=sys.stderr)
            return 2
        sections = asyncio.run(_run(args, queries))
    except (ConnectionError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for section in sections:
        print(f"\nConcurrency {section.concurrency}\n\n{render_table(section.stats)}")
    if args.output is not None:
        setup = Setup(
            date=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"),
            commit=args.commit or _git_commit(),
            target=args.target or f"HTTP API at `{args.url}`",
            corpus=args.corpus,
            index=args.index,
            hardware=args.hardware,
            platform=platform.platform(),
            python=platform.python_version(),
            k=args.k,
            queries=len(queries),
            warmup=args.warmup,
            requests=args.requests,
            rerank_requests=args.rerank_requests,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_markdown(setup, sections), encoding="utf-8")

    errors = sum(s.errors for section in sections for s in section.stats)
    if errors:
        print(f"error: {errors} request(s) failed or were not answered with 2xx", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
