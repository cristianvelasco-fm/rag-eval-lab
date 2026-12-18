"""Lexical retrievers: BM25 (pg_search) and `ts_rank_cd` (built-in full-text search)."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# (doc_id, chunk score, chunk text), best first.
ChunkRow = tuple[str, float, str]

_BM25_SQL = text(
    """
    SELECT doc_id, pdb.score(id) AS score, text
    FROM chunks
    WHERE text ||| :query AND index_name = :index_name
    ORDER BY score DESC, id
    LIMIT :limit
    """
)

# `plainto_tsquery` ANDs the lexemes of the query as quoted terms. Turning ' & ' into ' | '
# gives OR semantics; it is safe because a quoted lexeme never contains spaces.
_OR_QUERY_SQL = text("SELECT replace(plainto_tsquery('english', :query)::text, ' & ', ' | ')")

_TS_RANK_SQL = text(
    """
    SELECT doc_id, ts_rank_cd(tsv, q) AS score, text
    FROM chunks, CAST(:tsquery AS tsquery) AS q
    WHERE tsv @@ q AND index_name = :index_name
    ORDER BY score DESC, id
    LIMIT :limit
    """
)


async def bm25_rows(
    session: AsyncSession, index_name: str, query: str, limit: int
) -> list[ChunkRow]:
    """BM25 chunk hits with their text.

    The query is bound as a parameter and `|||` treats it as plain text, so quotes, colons,
    parentheses and `AND`/`OR` are ordinary tokens rather than query syntax.
    """
    result = await session.execute(
        _BM25_SQL, {"query": query, "index_name": index_name, "limit": limit}
    )
    return [(row.doc_id, float(row.score), row.text) for row in result]


async def ts_rank_rows(
    session: AsyncSession, index_name: str, query: str, limit: int
) -> list[ChunkRow]:
    """`ts_rank_cd` chunk hits with their text, matching any query lexeme (OR semantics)."""
    tsquery = (await session.execute(_OR_QUERY_SQL, {"query": query})).scalar_one()
    if not tsquery:
        return []
    result = await session.execute(
        _TS_RANK_SQL, {"tsquery": tsquery, "index_name": index_name, "limit": limit}
    )
    return [(row.doc_id, float(row.score), row.text) for row in result]


async def bm25_chunks(
    session: AsyncSession, index_name: str, query: str, limit: int
) -> list[tuple[str, float]]:
    """Top `limit` chunks by BM25 as `(doc_id, score)`, best first."""
    rows = await bm25_rows(session, index_name, query, limit)
    return [(doc_id, score) for doc_id, score, _ in rows]


async def ts_rank_chunks(
    session: AsyncSession, index_name: str, query: str, limit: int
) -> list[tuple[str, float]]:
    """Top `limit` chunks by `ts_rank_cd` as `(doc_id, score)`, best first.

    Returns `[]` without ranking when the query has no lexemes (for example only stopwords).
    """
    rows = await ts_rank_rows(session, index_name, query, limit)
    return [(doc_id, score) for doc_id, score, _ in rows]
