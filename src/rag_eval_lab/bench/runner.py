"""Drive `POST /search` over HTTP and time it."""

import asyncio
import time
from collections.abc import Sequence
from typing import Any

import httpx

from rag_eval_lab.bench.report import StrategyStats, summarize
from rag_eval_lab.retrieve.search import Strategy

# Strategies that rescore candidates with the cross-encoder: orders of magnitude slower.
RERANK_STRATEGIES: frozenset[str] = frozenset({"hybrid_linear_rerank"})


async def _timed_search(client: httpx.AsyncClient, body: dict[str, Any]) -> float | None:
    """Wall time of one request in milliseconds, or None if it did not end in a 2xx."""
    start = time.perf_counter()
    try:
        response = await client.post("/search", json=body)
    except httpx.HTTPError:
        return None
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms if response.is_success else None


async def _drive(
    client: httpx.AsyncClient, bodies: Sequence[dict[str, Any]], concurrency: int
) -> list[float | None]:
    """Send every body with at most `concurrency` requests in flight, keeping the order."""
    results: list[float | None] = [None] * len(bodies)
    pending = iter(range(len(bodies)))

    async def worker() -> None:
        for i in pending:
            results[i] = await _timed_search(client, bodies[i])

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(bodies)))))
    return results


def build_bodies(
    queries: Sequence[str], strategy: Strategy, index: str, k: int, count: int, offset: int
) -> list[dict[str, Any]]:
    """`count` search bodies over `queries` in order, starting at `offset` and wrapping around."""
    return [
        {
            "query": queries[(offset + i) % len(queries)],
            "strategy": strategy,
            "index": index,
            "k": k,
        }
        for i in range(count)
    ]


async def measure_strategy(
    client: httpx.AsyncClient,
    queries: Sequence[str],
    strategy: Strategy,
    *,
    index: str,
    k: int,
    requests: int,
    warmup: int,
    concurrency: int,
) -> StrategyStats:
    """Warm up, then time `requests` searches of one strategy.

    Warmup uses the first queries; the measured requests continue from where it stopped.
    """
    await _drive(client, build_bodies(queries, strategy, index, k, warmup, 0), concurrency)
    bodies = build_bodies(queries, strategy, index, k, requests, warmup)
    start = time.perf_counter()
    results = await _drive(client, bodies, concurrency)
    wall_s = time.perf_counter() - start
    latencies = [ms for ms in results if ms is not None]
    return summarize(strategy, latencies, len(results) - len(latencies), wall_s)


async def run_benchmark(
    client: httpx.AsyncClient,
    queries: Sequence[str],
    strategies: Sequence[Strategy],
    *,
    index: str,
    k: int,
    requests: int,
    rerank_requests: int,
    warmup: int,
    concurrency: int,
) -> list[StrategyStats]:
    """Measure each strategy in turn, so strategies never compete for the same cores."""
    if not queries:
        raise ValueError("no queries to send")
    return [
        await measure_strategy(
            client,
            queries,
            strategy,
            index=index,
            k=k,
            requests=rerank_requests if strategy in RERANK_STRATEGIES else requests,
            warmup=warmup,
            concurrency=concurrency,
        )
        for strategy in strategies
    ]
