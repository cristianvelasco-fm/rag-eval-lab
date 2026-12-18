"""Partition chunks by index name so BM25 statistics are computed per profile.

ParadeDB allows a single BM25 index per relation, and its statistics (IDF) span the whole
relation. Partitioning `chunks` by LIST (index_name) gives every profile its own partition and
therefore its own BM25 statistics. Indexes are defined once on the parent and PostgreSQL creates
them on each partition, including partitions created later.

The primary key becomes (index_name, id) because a primary key on a partitioned table must
include the partition key. Existing rows, ids and embeddings are copied, not recomputed.

Revision ID: 0002
Revises: 0001
"""

import re
from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_COLUMNS = "id, index_name, doc_id, ordinal, text, embedding"


def _partition_name(index_name: str) -> str:
    # Frozen copy of the naming rule used by the application (`rag_eval_lab.db.partitions`).
    if not _NAME.fullmatch(index_name) or len(index_name) > 56:
        raise ValueError(f"cannot partition chunks of index {index_name!r}: invalid index name")
    return "chunks_" + index_name.replace("-", "_")


def _create_indexes() -> None:
    # Parallel index builds need shared memory segments that can exceed the 64 MB /dev/shm
    # of a default Docker container on a large corpus; build serially instead.
    op.execute("SET LOCAL max_parallel_maintenance_workers = 0")
    op.execute(
        """
        CREATE INDEX chunks_embedding_hnsw_idx ON chunks
        USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
        """
    )
    op.execute("CREATE INDEX chunks_tsv_gin_idx ON chunks USING gin (tsv)")
    op.execute(
        """
        CREATE INDEX chunks_text_bm25_idx ON chunks USING paradedb (
            id,
            (text::pdb.simple('stemmer=english', 'stopwords_language=english')),
            (index_name::pdb.literal)
        )
        """
    )


def _drop_indexes() -> None:
    op.execute("DROP INDEX IF EXISTS chunks_text_bm25_idx")
    op.execute("DROP INDEX IF EXISTS chunks_tsv_gin_idx")
    op.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw_idx")


def _set_sequence_from(source: str) -> None:
    """Point `chunks_id_seq` just past the highest id copied from `source`."""
    op.execute(
        f"""
        SELECT setval('chunks_id_seq', COALESCE(MAX(id), 1), MAX(id) IS NOT NULL)
        FROM {source}
        """
    )


def _move_aside(table: str) -> None:
    """Rename `chunks`, its sequence and its named constraints so `chunks` can be recreated."""
    op.execute(f"ALTER TABLE chunks RENAME TO {table}")
    op.execute(f"ALTER SEQUENCE chunks_id_seq RENAME TO {table}_id_seq")
    unique = "chunks_index_name_doc_id_ordinal_key"
    op.execute(f"ALTER TABLE {table} RENAME CONSTRAINT chunks_pkey TO {table}_pkey")
    op.execute(f"ALTER TABLE {table} RENAME CONSTRAINT {unique} TO {table}_ordinal_key")
    op.execute(
        f"ALTER TABLE {table} RENAME CONSTRAINT chunks_index_name_doc_id_fkey TO {table}_doc_fkey"
    )


def upgrade() -> None:
    bind = op.get_bind()
    quote = bind.dialect.identifier_preparer.quote

    _drop_indexes()
    _move_aside("chunks_unpartitioned")
    op.execute(
        """
        CREATE TABLE chunks (
            id bigserial,
            index_name text NOT NULL,
            doc_id text NOT NULL,
            ordinal integer NOT NULL,
            text text NOT NULL,
            embedding vector(384) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            CONSTRAINT chunks_pkey PRIMARY KEY (index_name, id),
            CONSTRAINT chunks_index_name_doc_id_ordinal_key UNIQUE (index_name, doc_id, ordinal),
            CONSTRAINT chunks_index_name_doc_id_fkey FOREIGN KEY (index_name, doc_id)
                REFERENCES documents (index_name, doc_id) ON DELETE CASCADE
        ) PARTITION BY LIST (index_name)
        """
    )

    names = bind.exec_driver_sql(
        "SELECT DISTINCT index_name FROM chunks_unpartitioned ORDER BY index_name"
    ).scalars()
    for index_name in names.all():
        literal = "'" + index_name.replace("'", "''") + "'"
        op.execute(
            f"CREATE TABLE {quote(_partition_name(index_name))} "
            f"PARTITION OF chunks FOR VALUES IN ({literal})"
        )

    # Copy before indexing so each index is built once, in bulk, per partition.
    op.execute(
        f"INSERT INTO chunks ({_COLUMNS}) SELECT {_COLUMNS} FROM chunks_unpartitioned ORDER BY id"
    )
    _set_sequence_from("chunks_unpartitioned")
    op.execute("DROP TABLE chunks_unpartitioned")
    _create_indexes()


def downgrade() -> None:
    _drop_indexes()
    _move_aside("chunks_partitioned")
    op.execute(
        """
        CREATE TABLE chunks (
            id bigserial CONSTRAINT chunks_pkey PRIMARY KEY,
            index_name text NOT NULL,
            doc_id text NOT NULL,
            ordinal integer NOT NULL,
            text text NOT NULL,
            embedding vector(384) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            CONSTRAINT chunks_index_name_doc_id_ordinal_key UNIQUE (index_name, doc_id, ordinal),
            CONSTRAINT chunks_index_name_doc_id_fkey FOREIGN KEY (index_name, doc_id)
                REFERENCES documents (index_name, doc_id) ON DELETE CASCADE
        )
        """
    )
    op.execute(
        f"INSERT INTO chunks ({_COLUMNS}) SELECT {_COLUMNS} FROM chunks_partitioned ORDER BY id"
    )
    _set_sequence_from("chunks_partitioned")
    # Dropping the parent drops every partition with it.
    op.execute("DROP TABLE chunks_partitioned")
    _create_indexes()
