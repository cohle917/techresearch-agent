"""Keep authoritative document versions and chunks in a local SQLite catalog."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from knowledge_agent.models import Chunk


class IntegrityError(ValueError):
    """Reject incomplete or inconsistent evidence storage."""


class Catalog:
    """Publish complete document versions with one local transaction."""

    def __init__(self, directory: Path, *, binding: str) -> None:
        """Create a catalog bound to one cloud collection and embedding model."""
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "catalog.sqlite3"
        with self.connection() as connection:
            connection.executescript(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS versions (version_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, "
                "source_path TEXT NOT NULL, content_hash TEXT NOT NULL, chunk_count INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, "
                "record TEXT NOT NULL, FOREIGN KEY(version_id) REFERENCES versions(version_id));"
                "CREATE TABLE IF NOT EXISTS documents (document_id TEXT PRIMARY KEY, active_version TEXT NOT NULL, "
                "FOREIGN KEY(active_version) REFERENCES versions(version_id));"
                "CREATE INDEX IF NOT EXISTS chunks_version ON chunks(version_id);"
            )
            connection.execute(
                "INSERT OR IGNORE INTO settings VALUES ('binding', ?)", (binding,)
            )
            stored = connection.execute(
                "SELECT value FROM settings WHERE key='binding'"
            ).fetchone()
            if stored is None or stored[0] != binding:
                msg = "本地目录绑定了其他 Qdrant 地址、collection 或模型；请使用独立 KNOWLEDGE_DATA_DIR。"
                raise IntegrityError(msg)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Commit successful transactions and always close their connections."""
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def active_versions(self) -> list[str]:
        """Take a consistent snapshot of the published version identifiers."""
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT active_version FROM documents ORDER BY document_id"
            ).fetchall()
        return [row[0] for row in rows]

    def is_active(self, document_id: str, version_id: str) -> bool:
        """Check whether an import is already the published document version."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT active_version FROM documents WHERE document_id=?",
                (document_id,),
            ).fetchone()
        return row is not None and row[0] == version_id

    def stage(
        self,
        *,
        document_id: str,
        version_id: str,
        source_path: str,
        content_hash: str,
        chunks: list[Chunk],
    ) -> None:
        """Persist candidate evidence without making it searchable."""
        with self.connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO versions VALUES (?, ?, ?, ?, ?)",
                (version_id, document_id, source_path, content_hash, len(chunks)),
            )
            connection.executemany(
                "INSERT OR IGNORE INTO chunks VALUES (?, ?, ?)",
                [
                    (chunk.chunk_id, version_id, chunk.model_dump_json())
                    for chunk in chunks
                ],
            )

    def activate(self, document_id: str, version_id: str) -> None:
        """Publish a version only after its remote upload has been verified."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT chunk_count FROM versions WHERE version_id=? AND document_id=?",
                (version_id, document_id),
            ).fetchone()
            count = connection.execute(
                "SELECT COUNT(*) FROM chunks WHERE version_id=?", (version_id,)
            ).fetchone()
            if row is None or count is None or row[0] < 1 or row[0] != count[0]:
                msg = "候选文档版本不完整，不能切换生效版本。"
                raise IntegrityError(msg)
            connection.execute(
                "INSERT INTO documents VALUES (?, ?) ON CONFLICT(document_id) DO UPDATE SET active_version=excluded.active_version",
                (document_id, version_id),
            )

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Return source metadata from local authoritative records."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT record FROM chunks WHERE chunk_id=?", (chunk_id,)
            ).fetchone()
        if row is None:
            msg = "云端返回了本地目录中不存在的片段；请恢复对应本地目录。"
            raise IntegrityError(msg)
        return Chunk.model_validate(json.loads(row[0]))

    def version_chunks(self, version_id: str) -> list[Chunk]:
        """Load a staged version for retry-safe cloud verification."""
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT record FROM chunks WHERE version_id=? ORDER BY chunk_id",
                (version_id,),
            ).fetchall()
        return [Chunk.model_validate_json(row[0]) for row in rows]

    def content_hash(self, version_id: str) -> str:
        """Return the immutable original-file digest for snapshot verification."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT content_hash FROM versions WHERE version_id=?", (version_id,)
            ).fetchone()
        if row is None:
            msg = "引用的文档版本不在本地目录中。"
            raise IntegrityError(msg)
        return row[0]
