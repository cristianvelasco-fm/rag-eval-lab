import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import text

from rag_eval_lab import tracing
from rag_eval_lab.api import create_app
from rag_eval_lab.datasets.beir import load_beir
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed.hashing import HashEmbedder
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.settings import Settings, get_settings

pytestmark = pytest.mark.integration

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"
ENTRY = re.compile(r"^(?P<name>[a-z_0-9]+);dur=(?P<dur>\d+(\.\d+)?)$")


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
        docs = [{"id": d.id, "title": d.title, "text": d.text} for d in load_beir(MINI).corpus]
        resp = await c.post("/documents", json={"documents": docs})
        assert resp.status_code == 200
        yield c
    tracing.shutdown_tracing()


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.install(provider)
    yield exporter
    tracing.shutdown_tracing()


def _stages(header: str) -> dict[str, float]:
    stages: dict[str, float] = {}
    for entry in header.split(", "):
        match = ENTRY.match(entry)
        assert match, f"malformed Server-Timing entry: {entry!r}"
        stages[match["name"]] = float(match["dur"])
    return stages


async def test_server_timing_header_lists_stages(client: AsyncClient) -> None:
    resp = await client.post(
        "/search", json={"query": "how to make compost", "strategy": "hybrid_linear"}
    )
    assert resp.status_code == 200
    stages = _stages(resp.headers["server-timing"])
    assert list(stages) == ["bm25", "embed", "dense", "fuse"]
    assert all(dur >= 0 for dur in stages.values())

    resp = await client.post("/answer", json={"query": "how to make compost"})
    assert resp.status_code == 200
    stages = _stages(resp.headers["server-timing"])
    assert list(stages) == ["bm25", "embed", "dense", "fuse", "load_text", "extract"]
    assert all(dur >= 0 for dur in stages.values())


async def test_server_timing_names_the_strategy_stages(client: AsyncClient) -> None:
    async def stages_of(strategy: str) -> list[str]:
        resp = await client.post("/search", json={"query": "compost", "strategy": strategy})
        assert resp.status_code == 200
        return list(_stages(resp.headers["server-timing"]))

    assert await stages_of("ts_rank") == ["ts_rank", "fuse"]
    assert await stages_of("dense") == ["embed", "dense", "fuse"]
    assert await stages_of("hybrid_linear_rerank") == [
        "bm25",
        "embed",
        "dense",
        "fuse",
        "rerank",
    ]


async def test_server_timing_absent_without_stages(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert "server-timing" not in resp.headers


async def test_spans_exported_with_in_memory_exporter(
    client: AsyncClient, exporter: InMemorySpanExporter
) -> None:
    resp = await client.post("/answer", json={"query": "how to make compost"})
    assert resp.status_code == 200

    spans = exporter.get_finished_spans()
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1
    root = roots[0]
    assert root.name == "POST /answer"
    children = [s for s in spans if s.parent is not None]
    assert [s.name for s in children] == [
        "bm25",
        "embed",
        "dense",
        "fuse",
        "load_text",
        "extract",
    ]
    assert root.context is not None
    for child in children:
        assert child.parent is not None
        assert child.parent.span_id == root.context.span_id
        assert child.context is not None
        assert child.context.trace_id == root.context.trace_id


async def test_tracing_none_exports_nothing(
    client: AsyncClient, exporter: InMemorySpanExporter
) -> None:
    tracing.setup_tracing(Settings(tracing="none"))

    resp = await client.post("/search", json={"query": "how to make compost"})

    assert resp.status_code == 200
    assert exporter.get_finished_spans() == ()
    assert "embed" in _stages(resp.headers["server-timing"])
