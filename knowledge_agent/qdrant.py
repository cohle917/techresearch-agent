"""Store and retrieve cloud-generated vectors without a local embedding model."""

from collections.abc import Sequence
from typing import Protocol

from qdrant_client import QdrantClient, models

from knowledge_agent.catalog import IntegrityError
from knowledge_agent.config import (
    VECTOR_NAME,
    VECTOR_SIZE,
    ConfigurationError,
    Settings,
)
from knowledge_agent.models import Chunk


class RemoteError(RuntimeError):
    """Report a cloud operation failure without including request bodies or keys."""


class VectorStore(Protocol):
    """Define the cloud boundary for deterministic offline tests."""

    def upload(self, chunks: list[Chunk]) -> None:
        """Upload and verify a complete candidate version."""
        ...

    def verify(self, chunks: list[Chunk]) -> None:
        """Check previously imported evidence without generating new embeddings."""
        ...

    def search(
        self, query: str, versions: list[str], *, limit: int
    ) -> list[tuple[str, float, dict[str, object]]]:
        """Search only published versions and return their provenance payloads."""
        ...

    def close(self) -> None:
        """Release network resources."""
        ...


def payload_for(chunk: Chunk) -> dict[str, object]:
    """Return cloud evidence fields without exposing local filesystem paths."""
    return chunk.model_dump(mode="json", exclude={"snapshot_path"})


class QdrantStore:
    """Use one named multilingual vector with explicit cloud inference."""

    def __init__(self, settings: Settings) -> None:
        """Defer client construction until the first cloud operation."""
        self.settings = settings
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        """Validate credentials before opening a cloud client."""
        self.settings.require_qdrant()
        if self._client is None:
            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                cloud_inference=True,
                timeout=60,
            )
        return self._client

    def close(self) -> None:
        """Close an initialized client, leaving all remote records intact."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _check_schema(self) -> models.CollectionInfo:
        info = self.client.get_collection(self.settings.qdrant_collection)
        vectors = info.config.params.vectors
        vector = vectors.get(VECTOR_NAME) if isinstance(vectors, dict) else None
        if (
            vector is None
            or vector.size != VECTOR_SIZE
            or vector.distance != models.Distance.COSINE
        ):
            msg = "Qdrant collection 与预期的多语言 E5 命名向量、384 维或 Cosine 距离不兼容；请配置独立 collection。"
            raise IntegrityError(msg)
        return info

    def ensure_collection(self) -> None:
        """Create only an absent collection and never recreate existing data."""
        name = self.settings.qdrant_collection
        if not self.client.collection_exists(name):
            self.client.create_collection(
                name,
                vectors_config={
                    VECTOR_NAME: models.VectorParams(
                        size=VECTOR_SIZE, distance=models.Distance.COSINE
                    )
                },
            )
        info = self._check_schema()
        if "version_id" not in info.payload_schema:
            self.client.create_payload_index(
                name, "version_id", models.PayloadSchemaType.KEYWORD, wait=True
            )
        elif (
            info.payload_schema["version_id"].data_type
            != models.PayloadSchemaType.KEYWORD
        ):
            msg = "version_id 必须使用 keyword 索引，请配置独立 collection。"
            raise IntegrityError(msg)

    def upload(self, chunks: list[Chunk]) -> None:
        """Wait for each upload batch, then verify every point and its payload."""
        try:
            self.ensure_collection()
            for start in range(0, len(chunks), 64):
                batch = chunks[start : start + 64]
                points = [
                    models.PointStruct(
                        id=chunk.chunk_id,
                        vector={
                            VECTOR_NAME: models.Document(
                                text=f"passage: {chunk.text}",
                                model=self.settings.embedding_model,
                            )
                        },
                        payload=payload_for(chunk),
                    )
                    for chunk in batch
                ]
                self.client.upsert(self.settings.qdrant_collection, points, wait=True)
                self._verify(batch)
        except (IntegrityError, ConfigurationError):
            raise
        except Exception as error:
            msg = f"Qdrant 入库未完成（{type(error).__name__}）；旧版本保持可用，可重新导入。"
            raise RemoteError(msg) from None

    def _verify(self, chunks: Sequence[Chunk]) -> None:
        records = self.client.retrieve(
            self.settings.qdrant_collection,
            ids=[chunk.chunk_id for chunk in chunks],
            with_payload=True,
            with_vectors=[VECTOR_NAME],
        )
        stored = {str(record.id): record.payload for record in records}
        vectors = {
            str(record.id): record.vector.get(VECTOR_NAME)
            if isinstance(record.vector, dict)
            else None
            for record in records
        }
        if any(
            stored.get(chunk.chunk_id) != payload_for(chunk)
            or not isinstance(vectors.get(chunk.chunk_id), list)
            or len(vectors[chunk.chunk_id]) != VECTOR_SIZE
            for chunk in chunks
        ):
            msg = "Qdrant 上传后的片段或来源信息不完整；候选版本未生效。"
            raise IntegrityError(msg)

    def verify(self, chunks: list[Chunk]) -> None:
        """Repair a missing filter index and check an unchanged cloud version."""
        try:
            self.ensure_collection()
            for start in range(0, len(chunks), 64):
                self._verify(chunks[start : start + 64])
        except (IntegrityError, ConfigurationError):
            raise
        except Exception as error:
            msg = (
                f"Qdrant 已有版本校验失败（{type(error).__name__}）；没有重新生成向量。"
            )
            raise RemoteError(msg) from None

    def search(
        self, query: str, versions: list[str], *, limit: int
    ) -> list[tuple[str, float, dict[str, object]]]:
        """Filter cloud similarity search to an active-version snapshot."""
        if not versions:
            return []
        try:
            self._check_schema()
            result = self.client.query_points(
                self.settings.qdrant_collection,
                query=models.Document(
                    text=f"query: {query}", model=self.settings.embedding_model
                ),
                using=VECTOR_NAME,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="version_id", match=models.MatchAny(any=versions)
                        )
                    ]
                ),
                limit=limit,
                with_payload=True,
            )
            return [
                (str(point.id), point.score, point.payload or {})
                for point in result.points
            ]
        except (IntegrityError, ConfigurationError):
            raise
        except Exception as error:
            msg = f"Qdrant 检索失败（{type(error).__name__}）；这不表示文档中没有答案。"
            raise RemoteError(msg) from None

    def doctor(self) -> dict[str, str]:
        """Check configuration, schema, and inference without writing cloud data."""
        try:
            if not self.client.collection_exists(self.settings.qdrant_collection):
                return {
                    "status": "needs_initialization",
                    "inference": "not_tested",
                    "message": "首次 ingest 将创建 collection，随后可再次运行 doctor。",
                }
            info = self._check_schema()
            if "version_id" not in info.payload_schema:
                return {
                    "status": "needs_initialization",
                    "inference": "not_tested",
                    "message": "缺少 version_id 过滤索引；重新 ingest 后再运行 doctor。",
                }
            if (
                info.payload_schema["version_id"].data_type
                != models.PayloadSchemaType.KEYWORD
            ):
                msg = "version_id 必须使用 keyword 索引。"
                raise IntegrityError(msg)
            self.client.query_points(
                self.settings.qdrant_collection,
                query=models.Document(
                    text="query: connection test", model=self.settings.embedding_model
                ),
                using=VECTOR_NAME,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="version_id",
                            match=models.MatchValue(value="__diagnostic__"),
                        )
                    ]
                ),
                limit=1,
                with_payload=False,
            )
            return {
                "status": "ready",
                "inference": "ok",
                "collection": self.settings.qdrant_collection,
            }
        except (IntegrityError, ConfigurationError):
            raise
        except Exception as error:
            msg = f"Qdrant 健康检查失败（{type(error).__name__}）；请检查地址、权限、网络及 Cloud Inference。"
            raise RemoteError(msg) from None
