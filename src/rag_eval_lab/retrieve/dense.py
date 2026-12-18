"""Dense retriever over the pgvector HNSW index (cosine distance)."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.retrieve.lexical import ChunkRow

# pgvector rejects ef_search above 1000.
_MIN_EF_SEARCH = 100
_MAX_EF_SEARCH = 1000

# The inner query orders directly by the distance expression so the HNSW index is usable.
# `relaxed_order` iterative scans can return rows slightly out of order, hence the re-sort.
# MATERIALIZED keeps the planner from folding the re-sort into the index scan.
_DENSE_SQL = text(
    """
    WITH nearest AS MATERIALIZED (
        SELECT id, doc_id, text, embedding <=> CAST(:vector AS vector) AS distance
        FROM chunks
        WHERE index_name = :index_name
        ORDER BY embedding <=> CAST(:vector AS vector)
        LIMIT :limit
    )
    SELECT doc_id, 1 - distance AS score, text
    FROM nearest
    ORDER BY distance, id
    """
)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


async def dense_rows(
    session: AsyncSession, index_name: str, vector: list[float], limit: int
) -> list[ChunkRow]:
    """Nearest chunks with their text, scored as `1 - cosine distance`."""
    ef_search = min(_MAX_EF_SEARCH, max(_MIN_EF_SEARCH, limit))
    # Transaction-local settings, equivalent to SET LOCAL.
    await session.execute(
        text("SELECT set_config('hnsw.ef_search', :value, true)"), {"value": str(ef_search)}
    )
    # Without iterative scans a filtered HNSW query can return fewer than `limit` rows.
    await session.execute(text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"))
    result = await session.execute(
        _DENSE_SQL,
        {"vector": _vector_literal(vector), "index_name": index_name, "limit": limit},
    )
    return [(row.doc_id, float(row.score), row.text) for row in result]


async def dense_chunks(
    session: AsyncSession, index_name: str, vector: list[float], limit: int
) -> list[tuple[str, float]]:
    """Top `limit` chunks by cosine similarity as `(doc_id, score)`, best first."""
    rows = await dense_rows(session, index_name, vector, limit)
    return [(doc_id, score) for doc_id, score, _ in rows]
