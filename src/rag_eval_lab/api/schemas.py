"""Request and response models of the HTTP API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_eval_lab.retrieve.search import Strategy

MAX_QUERY_CHARS = 1000
MAX_DOCUMENTS = 500


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentIn(_Model):
    id: Annotated[str, Field(min_length=1)]
    title: str = ""
    text: str


class IngestRequest(_Model):
    index: str = "fixed-256"
    documents: Annotated[list[DocumentIn], Field(min_length=1, max_length=MAX_DOCUMENTS)]


class IngestResponse(_Model):
    ingested: int
    skipped: int
    replaced: int
    backfilled: int


class SearchRequest(_Model):
    query: Annotated[str, Field(max_length=MAX_QUERY_CHARS)]
    index: str = "fixed-256"
    strategy: Strategy = "hybrid_rrf"
    k: Annotated[int, Field(ge=1, le=100)] = 10

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class SearchHit(_Model):
    doc_id: str
    score: float
    snippet: str


class SearchResponse(_Model):
    results: list[SearchHit]
    strategy: Strategy
    index: str
    took_ms: float
