"""Coordinate immutable local sources with staged Qdrant cloud ingestion."""

import hashlib
import json
import os
from pathlib import Path
from types import TracebackType
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel

from knowledge_agent.catalog import Catalog, IntegrityError
from knowledge_agent.chunking import (
    CHUNKING_FINGERPRINT,
    TokenizerProtocol,
    chunk_document,
)
from knowledge_agent.config import Settings
from knowledge_agent.models import Chunk, Evidence
from knowledge_agent.parsing import parse_document
from knowledge_agent.qdrant import QdrantStore, VectorStore, payload_for


class IngestResult(BaseModel):
    """Describe whether an import published a new immutable version."""

    status: str
    document_id: str
    version_id: str
    chunks: int


class KnowledgeBase:
    """Keep source evidence local while indexing its vectors in Qdrant Cloud."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: VectorStore | None = None,
        tokenizer: TokenizerProtocol | None = None,
    ) -> None:
        """Bind one local catalog to one remote index, with injectable test adapters."""
        self.settings = settings
        binding = json.dumps(
            [
                settings.qdrant_url.rstrip("/"),
                settings.qdrant_collection,
                settings.embedding_model,
            ]
        )
        self.catalog = Catalog(settings.data_dir, binding=binding)
        self.store = store if store is not None else QdrantStore(settings)
        self.tokenizer = tokenizer

    @classmethod
    def from_settings(cls, settings: Settings) -> "KnowledgeBase":
        """Construct the default cloud-backed repository."""
        return cls(settings)

    def __enter__(self) -> "KnowledgeBase":
        """Keep a repository open for a bounded command or request."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release connections after both successful and failed requests."""
        self.close()

    def close(self) -> None:
        """Release network resources without removing stored evidence."""
        self.store.close()

    def _identity(self, path: Path, content: bytes) -> tuple[str, str, str]:
        digest = hashlib.sha256(content).hexdigest()
        document_id = str(uuid5(NAMESPACE_URL, os.path.normcase(str(path))))
        version_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{document_id}:{digest}:{CHUNKING_FINGERPRINT}:{self.settings.embedding_model}",
            )
        )
        return document_id, version_id, digest

    def _snapshot(
        self, path: Path, content: bytes, document_id: str, version_id: str
    ) -> Path:
        directory = self.settings.data_dir / "sources" / document_id / version_id
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = directory / path.name
        try:
            with snapshot.open("xb") as output:
                output.write(content)
        except FileExistsError:
            if snapshot.read_bytes() != content:
                msg = "本地不可变原件快照损坏；请恢复原件后重试。"
                raise IntegrityError(msg) from None
        return snapshot.resolve()

    def ingest(self, path: Path) -> IngestResult:
        """Publish a document only after all its cloud evidence is verified.

        Args:
            path: Explicit source file; directories and recursive import are unsupported.

        Returns:
            The active immutable version and its chunk count.
        """
        path = Path(path).expanduser().resolve(strict=True)
        if not path.is_file():
            msg = "ingest 只接受明确的文件路径，不接受目录。"
            raise ValueError(msg)
        content = path.read_bytes()
        document_id, version_id, digest = self._identity(path, content)
        snapshot = self._snapshot(path, content, document_id, version_id)
        if self.catalog.is_active(document_id, version_id):
            existing = self.catalog.version_chunks(version_id)
            self.store.verify(existing)
            return IngestResult(
                status="unchanged",
                document_id=document_id,
                version_id=version_id,
                chunks=len(existing),
            )
        chunks = chunk_document(
            parse_document(snapshot),
            document_id=document_id,
            version_id=version_id,
            source_name=path.name,
            snapshot_path=str(snapshot),
            tokenizer=self.tokenizer,
        )
        if not chunks:
            msg = "文档未生成可检索片段，版本未生效。"
            raise ValueError(msg)
        self.catalog.stage(
            document_id=document_id,
            version_id=version_id,
            source_path=str(path),
            content_hash=digest,
            chunks=chunks,
        )
        self.store.upload(chunks)
        self.catalog.activate(document_id, version_id)
        return IngestResult(
            status="indexed",
            document_id=document_id,
            version_id=version_id,
            chunks=len(chunks),
        )

    def search(self, query: str, *, limit: int = 8) -> list[Evidence]:
        """Retrieve only active versions and verify cloud provenance locally."""
        if not query.strip() or not 1 <= limit <= 50:
            msg = "检索问题不能为空，limit 必须介于 1 和 50。"
            raise ValueError(msg)
        versions = self.catalog.active_versions()
        results = self.store.search(query, versions, limit=limit) if versions else []
        evidence: list[Evidence] = []
        seen: set[str] = set()
        verified: set[str] = set()
        for chunk_id, score, payload in results:
            chunk = self.catalog.get_chunk(chunk_id)
            self._verify_hit(chunk, versions, payload)
            if chunk.version_id not in verified:
                digest = hashlib.sha256(
                    Path(chunk.snapshot_path).read_bytes()
                ).hexdigest()
                if digest != self.catalog.content_hash(chunk.version_id):
                    msg = "引用原件快照的内容校验失败，请恢复 KNOWLEDGE_DATA_DIR。"
                    raise IntegrityError(msg)
                verified.add(chunk.version_id)
            if chunk_id not in seen:
                evidence.append(Evidence(**chunk.model_dump(), score=score))
                seen.add(chunk_id)
        return evidence

    @staticmethod
    def _verify_hit(
        chunk: Chunk, versions: list[str], payload: dict[str, object]
    ) -> None:
        if chunk.version_id not in versions or payload != payload_for(chunk):
            msg = "检索结果的版本、正文或出处与本地目录不一致，已停止回答。"
            raise IntegrityError(msg)
        if not Path(chunk.snapshot_path).is_file():
            msg = "引用所需的本地原件快照缺失，请恢复 KNOWLEDGE_DATA_DIR。"
            raise IntegrityError(msg)
