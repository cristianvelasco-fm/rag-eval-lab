from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from `RAG_`-prefixed environment variables."""

    model_config = SettingsConfigDict(env_prefix="RAG_")

    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_threads: int | None = Field(default=None, ge=1)
    reranker_batch_size: int = Field(default=64, ge=1)
    reranker_max_length: int | None = Field(default=None, ge=1)
    rerank_depth: int = Field(default=100, ge=1, le=100)
    embedder: Literal["fastembed", "hash"] = "fastembed"
    data_dir: Path = Path("data")
    candidates: int = 100
    tracing: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
