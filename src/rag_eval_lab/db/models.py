"""ORM models for the search schema.

Every row is scoped by `index_name`, so several indexes (chunking profiles) can share the same
tables. Documents are keyed by `(index_name, doc_id)` and carry a `content_hash` that makes
ingestion idempotent. Chunks cascade-delete with their document.

The schema is managed by Alembic (`migrations/`). The BM25 index cannot be expressed with
SQLAlchemy and lives only in the migration, using the ParadeDB 0.28 syntax:

    CREATE INDEX chunks_text_bm25_idx ON chunks USING paradedb (
        id,
        (text::pdb.simple('stemmer=english', 'stopwords_language=english')),
        (index_name::pdb.literal)
    );

The tokenizer stems and drops English stopwords (as the Elasticsearch english analyzer used by
published BEIR baselines does), so a stopword-only query matches nothing.

`index_name` is indexed as a literal (unanalyzed) field so the filter is pushed into the BM25
scan instead of being applied afterwards. A scored, filtered BM25 query (`|||` is a match
disjunction, i.e. OR semantics over the query terms):

    SELECT id, pdb.score(id) AS score
    FROM chunks
    WHERE text ||| :query AND index_name = :index_name
    ORDER BY score DESC
    LIMIT :limit;

`chunks` is LIST-partitioned by `index_name`, one partition per chunking profile, created on
ingest (see `rag_eval_lab.db.partitions`). Each partition has its own BM25 statistics, so the IDF
of one profile does not depend on the others (ADR-0006). The primary key therefore includes
`index_name`, the partition key.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy import Computed, ForeignKeyConstraint, Index, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIM = 384


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    index_name: Mapped[str] = mapped_column(Text, primary_key=True)
    doc_id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, default="")
    content_hash: Mapped[str] = mapped_column(Text)
    # Original document text (without the title). Null on rows ingested before migration 0003.
    text: Mapped[str | None] = mapped_column(Text, nullable=True)


class Chunk(Base):
    __tablename__ = "chunks"

    index_name: Mapped[str] = mapped_column(Text, primary_key=True)
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(Text)
    ordinal: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)
    )

    __table_args__ = (
        UniqueConstraint("index_name", "doc_id", "ordinal"),
        ForeignKeyConstraint(
            ["index_name", "doc_id"],
            ["documents.index_name", "documents.doc_id"],
            ondelete="CASCADE",
        ),
        Index(
            "chunks_embedding_hnsw_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("chunks_tsv_gin_idx", "tsv", postgresql_using="gin"),
        {"postgresql_partition_by": "LIST (index_name)"},
    )
