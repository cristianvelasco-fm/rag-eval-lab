"""Request-scoped dependencies, resolved from `app.state`."""

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.rerank.base import Reranker


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield one session per request, closed when the response is done."""
    async with request.app.state.session_factory() as session:
        yield session


def get_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_reranker(request: Request) -> Reranker:
    reranker: Reranker = request.app.state.reranker
    return reranker
