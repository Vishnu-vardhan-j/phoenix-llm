"""SQLite registry of RAG source documents with version and verification date."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path


class DocumentRegistry:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    version TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    language TEXT NOT NULL,
                    last_verified TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def add(
        self,
        doc_id: str,
        title: str,
        url: str,
        version: str,
        source_type: str,
        language: str,
        last_verified: str,
        content: str,
    ) -> None:
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        with self.connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO documents
                   (id, title, url, version, source_type, language, last_verified, content_sha256)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (doc_id, title, url, version, source_type, language, last_verified, digest),
            )

    def get(self, doc_id: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
        if row is None:
            return None
        columns = (
            "id", "title", "url", "version", "source_type", "language",
            "last_verified", "content_sha256", "created_at",
        )
        return dict(zip(columns, row))
