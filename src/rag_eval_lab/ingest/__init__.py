"""Document ingestion: chunking and idempotent storage."""

from rag_eval_lab.ingest.chunking import PROFILES, Chunk, ChunkingProfile, chunk_document
from rag_eval_lab.ingest.service import IngestResult, UnknownIndexError, content_hash, ingest

__all__ = [
    "PROFILES",
    "Chunk",
    "ChunkingProfile",
    "IngestResult",
    "UnknownIndexError",
    "chunk_document",
    "content_hash",
    "ingest",
]
