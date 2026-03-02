from typing import Any
import json

from psycopg import connect
from psycopg.rows import dict_row
from psycopg import sql

from pdf_rag_qa.config import Settings

from pdf_rag_qa.models import RetrievedChunk


class VectorStore:
    def __init__(self, settings: Settings) -> None:
        self._table = settings.pg_table
        self._vector_dimensions = settings.vector_dimensions
        self._dsn = (
            f"host={settings.pg_host} "
            f"port={settings.pg_port} "
            f"dbname={settings.pg_database} "
            f"user={settings.pg_user} "
            f"password={settings.pg_password} "
            f"sslmode={settings.pg_sslmode}"
        )
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with connect(self._dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                except Exception:
                    # Extension might already exist but be disallowed for current role.
                    pass

                try:
                    cur.execute(
                        sql.SQL(
                            """
                            CREATE TABLE IF NOT EXISTS {table} (
                                id TEXT PRIMARY KEY,
                                source TEXT NOT NULL,
                                page_number INTEGER NOT NULL,
                                content TEXT NOT NULL,
                                embedding VECTOR({dims}) NOT NULL,
                                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                            )
                            """
                        ).format(
                            table=sql.Identifier(self._table),
                            dims=sql.SQL(str(self._vector_dimensions)),
                        )
                    )
                except Exception as exc:
                    raise ValueError(
                        "Failed to initialize pgvector table. "
                        "Ensure PostgreSQL is reachable and pgvector is installed."
                    ) from exc

                cur.execute(
                    sql.SQL(
                        """
                        CREATE INDEX IF NOT EXISTS {index_name}
                        ON {table} USING ivfflat (embedding vector_cosine_ops)
                        """
                    ).format(
                        index_name=sql.Identifier(f"{self._table}_embedding_idx"),
                        table=sql.Identifier(self._table),
                    )
                )

    def add_chunks(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return

        if len(embeddings[0]) != self._vector_dimensions:
            raise ValueError(
                f"Embedding dimensions mismatch. "
                f"Expected {self._vector_dimensions}, got {len(embeddings[0])}."
            )

        rows = []
        for chunk_id, embedding, text, metadata in zip(ids, embeddings, texts, metadatas):
            rows.append(
                (
                    chunk_id,
                    str(metadata.get("source", "unknown")),
                    int(metadata.get("page_number", -1)),
                    text,
                    json.dumps(embedding),
                )
            )

        with connect(self._dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    sql.SQL(
                        """
                        INSERT INTO {table} (id, source, page_number, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                            source = EXCLUDED.source,
                            page_number = EXCLUDED.page_number,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding
                        """
                    ).format(table=sql.Identifier(self._table)),
                    rows,
                )

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        if len(query_embedding) != self._vector_dimensions:
            raise ValueError(
                f"Query embedding dimensions mismatch. "
                f"Expected {self._vector_dimensions}, got {len(query_embedding)}."
            )

        rows: list[dict[str, Any]]
        with connect(self._dsn, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        SELECT
                            id,
                            source,
                            page_number,
                            content,
                            (embedding <=> %s::vector) AS distance
                        FROM {table}
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """
                    ).format(table=sql.Identifier(self._table)),
                    (json.dumps(query_embedding), json.dumps(query_embedding), top_k),
                )
                rows = cur.fetchall()

                # Fallback for environments where ANN index scans can return
                # fewer/zero rows unexpectedly for very small datasets.
                if not rows and top_k > 0:
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT
                                id,
                                source,
                                page_number,
                                content,
                                (embedding <=> %s::vector) AS distance
                            FROM {table}
                            ORDER BY embedding <=> %s::vector
                            LIMIT %s
                            """
                        ).format(table=sql.Identifier(self._table)),
                        (json.dumps(query_embedding), json.dumps(query_embedding), top_k),
                    )
                    rows = cur.fetchall()

        items: list[RetrievedChunk] = []
        for row in rows:
            items.append(
                RetrievedChunk(
                    id=str(row["id"]),
                    source=str(row["source"]),
                    page_number=int(row["page_number"]),
                    text=str(row["content"]),
                    distance=float(row["distance"]),
                )
            )
        return items

    def count(self) -> int:
        with connect(self._dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {table}").format(
                        table=sql.Identifier(self._table)
                    )
                )
                row = cur.fetchone()
                return int(row[0] if row else 0)
