from collections.abc import AsyncIterator
from pathlib import Path
from typing import get_args

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from rag_eval_lab.api import create_app
from rag_eval_lab.bench.report import render_table
from rag_eval_lab.bench.runner import run_benchmark
from rag_eval_lab.datasets.beir import load_beir
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed.hashing import HashEmbedder
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.retrieve.search import Strategy
from rag_eval_lab.settings import get_settings

pytestmark = pytest.mark.integration

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


@pytest.fixture
async def client(migrated_database: str) -> AsyncIterator[AsyncClient]:
    get_settings.cache_clear()
    engine = make_engine(migrated_database)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()
    app = create_app(HashEmbedder(), OverlapReranker())
    # ASGITransport does not run the lifespan, so enter it explicitly.
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


async def test_benchmark_measures_every_strategy_without_errors(client: AsyncClient) -> None:
    dataset = load_beir(MINI)
    docs = [{"id": d.id, "title": d.title, "text": d.text} for d in dataset.corpus]
    assert (await client.post("/documents", json={"documents": docs})).status_code == 200

    strategies: list[Strategy] = list(get_args(Strategy))
    stats = await run_benchmark(
        client,
        list(dataset.queries.values()),
        strategies,
        index="fixed-256",
        k=3,
        requests=3,
        rerank_requests=2,
        warmup=1,
        concurrency=2,
    )

    assert [s.strategy for s in stats] == strategies
    assert all(s.errors == 0 for s in stats)
    assert {s.strategy: s.requests for s in stats} == {
        **dict.fromkeys(strategies, 3),
        "hybrid_linear_rerank": 2,
    }
    assert all(0 < s.p50_ms <= s.p95_ms <= s.max_ms for s in stats)
    table = render_table(stats)
    for strategy in strategies:
        assert f"`{strategy}`" in table


async def test_failed_requests_are_counted_as_errors(client: AsyncClient) -> None:
    stats = await run_benchmark(
        client,
        ["tomatoes"],
        ["bm25"],
        index="no-such-index",
        k=3,
        requests=2,
        rerank_requests=1,
        warmup=0,
        concurrency=1,
    )
    assert (stats[0].requests, stats[0].errors) == (2, 2)
