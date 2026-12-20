from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import load_beir
from rag_eval_lab.db.models import Chunk
from rag_eval_lab.embed import HashEmbedder
from rag_eval_lab.ingest import UnknownIndexError, ingest
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.retrieve import (
    Strategy,
    bm25_chunks,
    dense_chunks,
    search,
    ts_rank_chunks,
)

pytestmark = pytest.mark.integration

INDEX = "fixed-256"
MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"
STRATEGIES: list[Strategy] = [
    "bm25",
    "ts_rank",
    "dense",
    "hybrid_rrf",
    "hybrid_linear",
    "hybrid_linear_rerank",
]
RERANKER = OverlapReranker()
NASTY = 'what: (is) "this" AND OR'


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
async def indexed(db_session: AsyncSession, embedder: HashEmbedder) -> AsyncSession:
    await ingest(db_session, INDEX, load_beir(MINI).corpus, embedder)
    return db_session


async def _ids(
    session: AsyncSession, query: str, strategy: Strategy, embedder: HashEmbedder, k: int = 10
) -> list[str]:
    results = await search(session, INDEX, query, strategy, k, embedder, reranker=RERANKER)
    return [r.doc_id for r in results]


async def test_bm25_exact_term_ranks_doc_first(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    # "compost" appears (as "compost" and "Composting") only in d2.
    assert await _ids(indexed, "compost", "bm25", embedder) == ["d2"]
    chunks = await bm25_chunks(indexed, INDEX, "compost", 100)
    assert [doc_id for doc_id, _ in chunks] == ["d2"]
    assert chunks[0][1] > 0


async def test_ts_rank_or_semantics_matches_partial_query(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    # No document contains "unicorn", so an AND query would match nothing.
    ids = await _ids(indexed, "basil nematodes unicorn", "ts_rank", embedder)
    assert ids == ["d5"]
    both = await _ids(indexed, "compost roses", "ts_rank", embedder)
    assert sorted(both) == ["d2", "d4"]
    assert await ts_rank_chunks(indexed, INDEX, "the of ?", 100) == []


async def test_dense_returns_k(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    results = await search(indexed, INDEX, "compost pile leaves", "dense", 3, embedder)
    assert len(results) == 3
    assert results[0].doc_id == "d2"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    vector = embedder.embed_query("compost pile leaves")
    chunks = await dense_chunks(indexed, INDEX, vector, 100)
    assert chunks[0][0] == "d2"
    assert chunks[0][1] == pytest.approx(results[0].score)


async def test_hybrid_rrf_contains_union(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    query = "basil roses"
    lexical = set(await _ids(indexed, query, "bm25", embedder, k=100))
    dense = set(await _ids(indexed, query, "dense", embedder, k=100))
    fused = await _ids(indexed, query, "hybrid_rrf", embedder, k=100)
    assert lexical and dense
    assert set(fused) == lexical | dense
    assert len(fused) == len(set(fused))


async def test_stopword_query_lexical_empty_hybrid_falls_back_to_dense(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    query = "the of ?"
    assert await _ids(indexed, query, "bm25", embedder) == []
    assert await _ids(indexed, query, "ts_rank", embedder) == []
    dense = await _ids(indexed, query, "dense", embedder)
    assert dense
    assert await _ids(indexed, query, "hybrid_rrf", embedder) == dense
    assert await _ids(indexed, query, "hybrid_linear", embedder) == dense


async def test_k_larger_than_corpus(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    stored = (
        await indexed.execute(select(func.count(func.distinct(Chunk.doc_id))).select_from(Chunk))
    ).scalar_one()
    results = await search(indexed, INDEX, "watering tomatoes", "dense", 50, embedder)
    assert len(results) == stored
    assert 0 < stored < 50


async def test_unknown_index_raises(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    with pytest.raises(UnknownIndexError):
        await search(indexed, "no-such-index", "tomatoes", "bm25", 5, embedder)


async def test_index_with_no_documents_raises(
    db_session: AsyncSession, embedder: HashEmbedder
) -> None:
    with pytest.raises(UnknownIndexError):
        await search(db_session, INDEX, "tomatoes", "bm25", 5, embedder)


async def test_blank_query_raises(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    for query in ("", "   ", "\n\t "):
        with pytest.raises(ValueError, match="blank"):
            await search(indexed, INDEX, query, "bm25", 5, embedder)


@pytest.mark.parametrize("k", [0, -1, 101])
async def test_k_out_of_range_raises(indexed: AsyncSession, embedder: HashEmbedder, k: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 100"):
        await search(indexed, INDEX, "tomatoes", "bm25", k, embedder)


async def test_unknown_strategy_raises(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    with pytest.raises(ValueError, match="strategy"):
        await search(indexed, INDEX, "tomatoes", "nope", 5, embedder)  # type: ignore[arg-type]


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_results_are_deterministic(
    indexed: AsyncSession, embedder: HashEmbedder, strategy: Strategy
) -> None:
    first = await search(
        indexed, INDEX, "watering tomatoes plants", strategy, 5, embedder, reranker=RERANKER
    )
    second = await search(
        indexed, INDEX, "watering tomatoes plants", strategy, 5, embedder, reranker=RERANKER
    )
    assert first
    assert first == second


async def test_special_characters_are_plain_text(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    for strategy in STRATEGIES:
        await search(indexed, INDEX, NASTY, strategy, 5, embedder, reranker=RERANKER)
    # Every word of NASTY is a stopword, so the lexical retrievers find nothing.
    assert await _ids(indexed, NASTY, "bm25", embedder) == []
    assert await _ids(indexed, NASTY, "ts_rank", embedder) == []
    # Query syntax characters around a real term do not change which document matches.
    nasty_compost = 'compost: (leaves) "pile" AND OR -x ~2 * ^3 [a TO b] {c} \\ \''
    assert (await _ids(indexed, nasty_compost, "bm25", embedder))[0] == "d2"
    assert (await _ids(indexed, nasty_compost, "ts_rank", embedder))[0] == "d2"
    assert await _ids(indexed, "compost\x00", "bm25", embedder) == ["d2"]


async def test_snippet_is_text_of_best_chunk(indexed: AsyncSession, embedder: HashEmbedder) -> None:
    for strategy in STRATEGIES:
        results = await search(indexed, INDEX, "compost", strategy, 1, embedder, reranker=RERANKER)
        assert results[0].doc_id == "d2"
        assert "compost" in results[0].snippet.lower()


async def test_rerank_strategy_needs_a_reranker(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    with pytest.raises(ValueError, match="needs a reranker"):
        await search(indexed, INDEX, "tomatoes", "hybrid_linear_rerank", 5, embedder)


async def test_rerank_reorders_the_hybrid_linear_candidates(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    query = "watering tomatoes plants"
    hybrid = await search(indexed, INDEX, query, "hybrid_linear", 100, embedder)
    reranked = await search(
        indexed, INDEX, query, "hybrid_linear_rerank", 100, embedder, reranker=RERANKER
    )
    # Same candidate set, ordered by the reranker score computed on the best chunk text.
    assert {r.doc_id for r in reranked} == {r.doc_id for r in hybrid}
    assert [r.score for r in reranked] == sorted((r.score for r in reranked), reverse=True)
    snippets = {r.doc_id: r.snippet for r in hybrid}
    for r in reranked:
        assert r.score == RERANKER.rerank(query, [snippets[r.doc_id]])[0]


async def test_rerank_depth_reorders_only_the_prefix(
    indexed: AsyncSession, embedder: HashEmbedder
) -> None:
    query = "watering tomatoes plants"
    hybrid = await search(indexed, INDEX, query, "hybrid_linear", 100, embedder)
    reranked = await search(
        indexed,
        INDEX,
        query,
        "hybrid_linear_rerank",
        100,
        embedder,
        reranker=RERANKER,
        rerank_depth=3,
    )
    assert len(reranked) == len(hybrid)
    assert {r.doc_id for r in reranked[:3]} == {r.doc_id for r in hybrid[:3]}
    assert reranked[3:] == hybrid[3:]
