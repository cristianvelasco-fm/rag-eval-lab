"""FastAPI application factory."""

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, InterfaceError
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab import __version__
from rag_eval_lab.answer import make_extractor
from rag_eval_lab.answer.base import Extractor
from rag_eval_lab.answer.service import DocumentTextMissingError, answer
from rag_eval_lab.api.deps import get_embedder, get_reranker, get_session
from rag_eval_lab.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    CitationOut,
    IngestRequest,
    IngestResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.db.session import make_engine, session_factory
from rag_eval_lab.embed import make_embedder
from rag_eval_lab.embed.base import Embedder
from rag_eval_lab.ingest import UnknownIndexError, ingest
from rag_eval_lab.rerank import make_reranker
from rag_eval_lab.rerank.base import Reranker
from rag_eval_lab.retrieve.search import search
from rag_eval_lab.settings import get_settings
from rag_eval_lab.tracing import TracingMiddleware, setup_tracing, shutdown_tracing

READINESS_TIMEOUT_S = 2.0

Session = Annotated[AsyncSession, Depends(get_session)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
RerankerDep = Annotated[Reranker, Depends(get_reranker)]


@contextmanager
def _http_errors(index: str) -> Iterator[None]:
    """Map domain errors to HTTP errors without leaking internals."""
    try:
        yield
    except UnknownIndexError:
        raise HTTPException(status_code=404, detail=f"unknown index: {index}") from None
    except DocumentTextMissingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def create_app(embedder: Embedder | None = None, reranker: Reranker | None = None) -> FastAPI:
    """Build the API. Without `embedder` or `reranker`, one is created from the settings.

    The reranker loads its model on the first rerank request, not at startup.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        engine = make_engine(settings.database_url)
        app.state.settings = settings
        app.state.session_factory = session_factory(engine)
        app.state.embedder = embedder if embedder is not None else make_embedder(settings)
        app.state.reranker = reranker if reranker is not None else make_reranker(settings)
        app.state.extractors = {}
        setup_tracing(settings)
        try:
            yield
        finally:
            shutdown_tracing()
            await engine.dispose()

    app = FastAPI(
        title="rag-eval-lab",
        version=__version__,
        description="Ingest documents and search them with BM25, dense and hybrid retrieval.",
        lifespan=lifespan,
    )
    app.add_middleware(TracingMiddleware)

    @app.post("/documents", response_model=IngestResponse)
    async def post_documents(
        body: IngestRequest, session: Session, embedder: EmbedderDep
    ) -> IngestResponse:
        docs = [Document(id=d.id, title=d.title, text=d.text) for d in body.documents]
        with _http_errors(body.index):
            result = await ingest(session, body.index, docs, embedder)
        return IngestResponse(
            ingested=result.ingested,
            skipped=result.skipped,
            replaced=result.replaced,
            backfilled=result.backfilled,
        )

    @app.post("/search", response_model=SearchResponse)
    async def post_search(
        body: SearchRequest,
        session: Session,
        embedder: EmbedderDep,
        reranker: RerankerDep,
        request: Request,
    ) -> SearchResponse:
        start = time.perf_counter()
        with _http_errors(body.index):
            results = await search(
                session,
                body.index,
                body.query,
                body.strategy,
                body.k,
                embedder,
                candidates=request.app.state.settings.candidates,
                reranker=reranker,
                rerank_depth=request.app.state.settings.rerank_depth,
            )
        took_ms = (time.perf_counter() - start) * 1000
        return SearchResponse(
            results=[SearchHit(doc_id=r.doc_id, score=r.score, snippet=r.snippet) for r in results],
            strategy=body.strategy,
            index=body.index,
            took_ms=took_ms,
        )

    def extractor_for(request: Request, name: str) -> Extractor:
        """The app's extractor called `name`, created on first use."""
        cache: dict[str, Extractor] = request.app.state.extractors
        if name not in cache:
            cache[name] = make_extractor(name, request.app.state.embedder)
        return cache[name]

    @app.post("/answer", response_model=AnswerResponse)
    async def post_answer(
        body: AnswerRequest,
        session: Session,
        embedder: EmbedderDep,
        reranker: RerankerDep,
        request: Request,
    ) -> AnswerResponse:
        start = time.perf_counter()
        with _http_errors(body.index):
            extracted, _ = await answer(
                session,
                body.index,
                body.query,
                body.strategy,
                body.k_docs,
                body.max_sentences,
                extractor_for(request, body.extractor),
                embedder,
                reranker,
                candidates=request.app.state.settings.candidates,
                rerank_depth=request.app.state.settings.rerank_depth,
            )
        took_ms = (time.perf_counter() - start) * 1000
        return AnswerResponse(
            answer=extracted.text,
            citations=[
                CitationOut(n=c.n, doc_id=c.doc_id, start=c.start, end=c.end, text=c.text)
                for c in extracted.citations
            ],
            strategy=body.strategy,
            index=body.index,
            extractor=body.extractor,
            took_ms=took_ms,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        try:
            async with asyncio.timeout(READINESS_TIMEOUT_S):
                async with request.app.state.session_factory() as session:
                    await session.execute(text("SELECT 1"))
        except (DBAPIError, InterfaceError, OSError, TimeoutError):
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(status_code=200, content={"status": "ready"})

    return app
