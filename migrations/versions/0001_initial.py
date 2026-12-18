"""Initial schema: documents, chunks and the HNSW, GIN and BM25 indexes.

Revision ID: 0001
Revises:
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_search")

    op.execute(
        """
        CREATE TABLE documents (
            index_name text NOT NULL,
            doc_id text NOT NULL,
            title text NOT NULL DEFAULT '',
            content_hash text NOT NULL,
            PRIMARY KEY (index_name, doc_id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE chunks (
            id bigserial PRIMARY KEY,
            index_name text NOT NULL,
            doc_id text NOT NULL,
            ordinal integer NOT NULL,
            text text NOT NULL,
            embedding vector(384) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            UNIQUE (index_name, doc_id, ordinal),
            FOREIGN KEY (index_name, doc_id)
                REFERENCES documents (index_name, doc_id) ON DELETE CASCADE
        )
        """
    )

    # Dense retrieval: approximate nearest neighbours by cosine distance.
    op.execute(
        """
        CREATE INDEX chunks_embedding_hnsw_idx ON chunks
        USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
        """
    )
    # ts_rank retrieval over the generated tsvector.
    op.execute("CREATE INDEX chunks_tsv_gin_idx ON chunks USING gin (tsv)")
    # BM25 retrieval (pg_search 0.28). The first column is the key; `index_name` is a literal
    # field so per-index filters are evaluated inside the BM25 scan.
    op.execute(
        """
        CREATE INDEX chunks_text_bm25_idx ON chunks USING paradedb (
            id,
            (text::pdb.simple('stemmer=english', 'stopwords_language=english')),
            (index_name::pdb.literal)
        )
        """
    )


def downgrade() -> None:
    # Extensions are left installed: they are database-wide and may predate this schema.
    op.execute("DROP INDEX IF EXISTS chunks_text_bm25_idx")
    op.execute("DROP INDEX IF EXISTS chunks_tsv_gin_idx")
    op.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw_idx")
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
