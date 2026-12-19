from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from rag_eval_lab import __version__
from rag_eval_lab.api import create_app
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed.hashing import HashEmbedder
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.settings import get_settings

pytestmark = pytest.mark.integration

UNREACHABLE_URL = "postgresql+asyncpg://rag:rag@127.0.0.1:1/rag"

DOCS = [
    {"id": "d1", "title": "Cats", "text": "Cats are small domesticated felines that purr."},
    {"id": "d2", "title": "Rockets", "text": "Rockets burn propellant to reach orbit."},
    {"id": "d3", "title": "Bread", "text": "Bread is baked from flour, water and yeast."},
]


async def _serve() -> AsyncIterator[AsyncClient]:
    app = create_app(HashEmbedder(), OverlapReranker())
    # ASGITransport does not run the lifespan, so enter it explicitly.
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


@pytest.fixture
async def client(migrated_database: str) -> AsyncIterator[AsyncClient]:
    get_settings.cache_clear()
    engine = make_engine(migrated_database)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()
    async for c in _serve():
        yield c


@pytest.fixture
async def offline_client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    """A client whose app points at a database nobody listens on."""
    monkeypatch.setenv("RAG_DATABASE_URL", UNREACHABLE_URL)
    get_settings.cache_clear()
    try:
        async for c in _serve():
            yield c
    finally:
        get_settings.cache_clear()


async def test_ingest_then_search_roundtrip(client: AsyncClient) -> None:
    resp = await client.post("/documents", json={"documents": DOCS})
    assert resp.status_code == 200
    assert resp.json() == {"ingested": 3, "skipped": 0, "replaced": 0, "backfilled": 0}

    resp = await client.post("/search", json={"query": "rockets orbit", "strategy": "bm25"})
    assert resp.status_code == 200
    assert resp.json()["results"][0]["doc_id"] == "d2"


async def test_search_response_shape(client: AsyncClient) -> None:
    await client.post("/documents", json={"documents": DOCS})
    resp = await client.post("/search", json={"query": "cats", "strategy": "dense", "k": 2})
    body = resp.json()
    assert set(body) == {"results", "strategy", "index", "took_ms"}
    assert body["strategy"] == "dense"
    assert body["index"] == "fixed-256"
    assert body["took_ms"] >= 0
    assert 0 < len(body["results"]) <= 2
    assert set(body["results"][0]) == {"doc_id", "score", "snippet"}


async def test_search_with_reranker_strategy(client: AsyncClient) -> None:
    await client.post("/documents", json={"documents": DOCS})
    resp = await client.post(
        "/search", json={"query": "rockets orbit", "strategy": "hybrid_linear_rerank", "k": 2}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["strategy"] == "hybrid_linear_rerank"
    assert body["results"][0]["doc_id"] == "d2"
    assert len(body["results"]) <= 2


async def test_ingest_twice_reports_skipped(client: AsyncClient) -> None:
    await client.post("/documents", json={"documents": DOCS})
    resp = await client.post("/documents", json={"documents": DOCS})
    assert resp.json() == {"ingested": 0, "skipped": 3, "replaced": 0, "backfilled": 0}


async def test_duplicate_ids_is_422(client: AsyncClient) -> None:
    resp = await client.post("/documents", json={"documents": [DOCS[0], DOCS[0]]})
    assert resp.status_code == 422
    assert "duplicate" in resp.json()["detail"]


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
async def test_blank_query_is_422(client: AsyncClient, query: str) -> None:
    resp = await client.post("/search", json={"query": query})
    assert resp.status_code == 422


async def test_query_too_long_is_422(client: AsyncClient) -> None:
    resp = await client.post("/search", json={"query": "a" * 1001})
    assert resp.status_code == 422


@pytest.mark.parametrize("k", [0, 101, -1])
async def test_k_out_of_range_is_422(client: AsyncClient, k: int) -> None:
    resp = await client.post("/search", json={"query": "cats", "k": k})
    assert resp.status_code == 422


async def test_unknown_index_is_404(client: AsyncClient) -> None:
    resp = await client.post("/search", json={"query": "cats", "index": "nope"})
    assert resp.status_code == 404
    assert resp.json() == {"detail": "unknown index: nope"}
    resp = await client.post("/documents", json={"index": "nope", "documents": DOCS})
    assert resp.status_code == 404


async def test_readyz_ok(client: AsyncClient) -> None:
    resp = await client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready"}


async def test_healthz_needs_no_db(offline_client: AsyncClient) -> None:
    resp = await offline_client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_readyz_unavailable_is_503(offline_client: AsyncClient) -> None:
    resp = await offline_client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "unavailable"}


async def test_openapi_schema_lists_endpoints(client: AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()
    assert schema["info"]["version"] == __version__
    assert set(schema["paths"]) == {"/documents", "/search", "/answer", "/healthz", "/readyz"}
