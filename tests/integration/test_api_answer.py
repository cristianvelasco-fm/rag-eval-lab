from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from rag_eval_lab.api import create_app
from rag_eval_lab.datasets.beir import load_beir
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed.hashing import HashEmbedder
from rag_eval_lab.rerank import OverlapReranker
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
        docs = [{"id": d.id, "title": d.title, "text": d.text} for d in load_beir(MINI).corpus]
        resp = await c.post("/documents", json={"documents": docs})
        assert resp.status_code == 200
        yield c


async def test_answer_returns_cited_sentences(client: AsyncClient) -> None:
    search = await client.post(
        "/search", json={"query": "how to make compost", "strategy": "hybrid_linear", "k": 5}
    )
    retrieved = {hit["doc_id"] for hit in search.json()["results"]}

    resp = await client.post("/answer", json={"query": "how to make compost"})

    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"answer", "citations", "strategy", "index", "extractor", "took_ms"}
    assert body["strategy"] == "hybrid_linear"
    assert body["extractor"] == "similarity"
    assert body["took_ms"] >= 0
    assert body["citations"]
    assert len(body["citations"]) <= 3
    assert {c["doc_id"] for c in body["citations"]} <= retrieved
    assert [c["n"] for c in body["citations"]] == list(range(1, len(body["citations"]) + 1))
    for citation in body["citations"]:
        assert set(citation) == {"n", "doc_id", "start", "end", "text"}
        assert f"{citation['text']} [{citation['n']}]" in body["answer"]


async def test_answer_lead_extractor_and_limits(client: AsyncClient) -> None:
    resp = await client.post(
        "/answer",
        json={"query": "tomatoes sun", "extractor": "lead", "max_sentences": 1, "k_docs": 2},
    )
    assert resp.status_code == 200
    assert len(resp.json()["citations"]) == 1


async def test_answer_no_hits_returns_empty(client: AsyncClient) -> None:
    resp = await client.post("/answer", json={"query": "the of and", "strategy": "bm25"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == ""
    assert resp.json()["citations"] == []


async def test_answer_missing_text_is_409(client: AsyncClient, migrated_database: str) -> None:
    engine = make_engine(migrated_database)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE documents SET text = NULL"))
    finally:
        await engine.dispose()

    resp = await client.post("/answer", json={"query": "how to make compost"})

    assert resp.status_code == 409
    assert "make index" in resp.json()["detail"]


async def test_answer_unknown_index_is_404(client: AsyncClient) -> None:
    resp = await client.post("/answer", json={"query": "compost", "index": "nope"})
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "   "},
        {"query": "compost", "k_docs": 0},
        {"query": "compost", "k_docs": 21},
        {"query": "compost", "max_sentences": 11},
        {"query": "compost", "extractor": "nope"},
    ],
)
async def test_answer_validates_request(client: AsyncClient, payload: dict[str, object]) -> None:
    resp = await client.post("/answer", json=payload)
    assert resp.status_code == 422
