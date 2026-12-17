import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.loader.models import SourceDocument


def ensure_ingestion_state_table(db_path: str) -> None:
    with sqlite3.connect(db_path, timeout=10) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_documents (
                doc_id TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL
            )
            """
        )


def get_indexed_documents(db_path: str) -> dict[str, dict[str, Any]]:
    with sqlite3.connect(db_path, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM ingestion_documents"
        ).fetchall()
    return {row["doc_id"]: dict(row) for row in rows}


def record_indexed_document(
    db_path: str,
    source: SourceDocument,
    *,
    fingerprint: str,
    embedding_model: str,
    chunk_count: int,
) -> None:
    metadata_json = json.dumps(
        source.metadata,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    with sqlite3.connect(db_path, timeout=10) as conn:
        conn.execute(
            """
            INSERT INTO ingestion_documents (
                doc_id,
                source_file,
                content_sha256,
                metadata_json,
                fingerprint,
                embedding_model,
                chunk_count,
                indexed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                source_file = excluded.source_file,
                content_sha256 = excluded.content_sha256,
                metadata_json = excluded.metadata_json,
                fingerprint = excluded.fingerprint,
                embedding_model = excluded.embedding_model,
                chunk_count = excluded.chunk_count,
                indexed_at = excluded.indexed_at
            """,
            (
                source.metadata["doc_id"],
                source.metadata["file"],
                source.content_sha256,
                metadata_json,
                fingerprint,
                embedding_model,
                chunk_count,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def remove_stale_indexed_documents(db_path: str, active_doc_ids: set[str]) -> None:
    with sqlite3.connect(db_path, timeout=10) as conn:
        rows = conn.execute("SELECT doc_id FROM ingestion_documents").fetchall()
        stale_ids = [row[0] for row in rows if row[0] not in active_doc_ids]
        if stale_ids:
            conn.executemany(
                "DELETE FROM ingestion_documents WHERE doc_id = ?",
                [(doc_id,) for doc_id in stale_ids],
            )
