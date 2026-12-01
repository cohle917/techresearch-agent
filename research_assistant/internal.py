"""Retrieve internal passages from a frozen catalog version set."""

import asyncio
from collections.abc import Awaitable, Callable
from threading import Event
from typing import Protocol, TypeVar

import httpx
from langgraph.errors import GraphBubbleUp
from pydantic import TypeAdapter
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.http.models import QueryResponse

from knowledge_agent.catalog import IntegrityError
from knowledge_agent.config import VECTOR_NAME, VECTOR_SIZE, Settings
from knowledge_agent.storage import KnowledgeBase
from research_assistant.execution import current_session
from research_assistant.models import CollectionResult, InternalEvidence, ResearchTask
from research_assistant.policy import ExecutionStopped
from research_assistant.registry import EvidenceRegistry, file_hash

LocalResult = TypeVar("LocalResult")
ReadResult = TypeVar("ReadResult")


class AsyncVectorClient(Protocol):
    """Describe cancellable cloud reads and asynchronous connection cleanup."""

    async def get_collection(self, collection_name: str) -> models.CollectionInfo:
        """Read the existing collection without changing its schema."""
        ...

    async def query_points(
        self,
        collection_name: str,
        *,
        query: models.Document,
        using: str,
        query_filter: models.Filter,
        limit: int,
        with_payload: bool,
    ) -> QueryResponse:
        """Search with cloud inference and an explicit frozen-version filter."""
        ...

    async def close(self) -> None:
        """Release asynchronous network connections."""
        ...


class InternalCollector:
    """Preserve the knowledge repository's provenance checks across a whole run."""

    def __init__(
        self,
        settings: Settings,
        *,
        repository_factory: Callable[[Settings], KnowledgeBase] | None = None,
        client_factory: Callable[..., AsyncVectorClient] | None = None,
        require_execution: bool = False,
    ) -> None:
        """Delay database creation until an internal task is actually collected."""
        self.settings = settings
        self._repository_factory = repository_factory or KnowledgeBase
        self._client_factory = client_factory or AsyncQdrantClient
        self._require_execution = require_execution
        self._repository: KnowledgeBase | None = None
        self._client: AsyncVectorClient | None = None
        self._versions: list[str] | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._cancelled = Event()

    async def collect(
        self, task: ResearchTask, registry: EvidenceRegistry
    ) -> CollectionResult:
        """Serialize catalog access while freezing versions at first retrieval."""
        async with self._lock:
            try:
                records = await self._search(task, registry)
                return CollectionResult(
                    task_id=task.task_id, source="internal", evidence=records
                )
            except asyncio.CancelledError:
                try:
                    await self.aclose()
                except Exception:
                    # Cleanup must not turn a cancelled request into a result.
                    pass
                raise
            except GraphBubbleUp:
                raise
            except Exception as error:
                return CollectionResult(
                    task_id=task.task_id,
                    source="internal",
                    errors=[f"internal_{type(error).__name__}"],
                )

    def _ensure_active(self) -> None:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise asyncio.CancelledError
        if self._closed:
            raise RuntimeError("internal_collector_closed")

    async def _local(self, action: Callable[[], LocalResult]) -> LocalResult:
        # Local SQLite and snapshot operations must not block Studio's event loop.
        # Drain only this short local phase on cancellation so it cannot mutate
        # collector state or the registry after collection has returned.
        worker = asyncio.create_task(asyncio.to_thread(action))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            self._cancelled.set()
            try:
                await worker
            except Exception:
                pass
            raise

    def _prepare_repository(self) -> None:
        if self._repository is None:
            self._repository = self._repository_factory(self.settings)
        if self._versions is None:
            session = current_session()
            stored = (
                session.ledger.records(session.run_id, "versions") if session else {}
            )
            value = stored.get("internal")
            self._versions = (
                TypeAdapter(list[str]).validate_python(value, strict=True)
                if value is not None
                else None
            )
            if self._versions is None:
                self._versions = list(self._repository.catalog.active_versions())
                if session is not None:
                    session.ledger.put(
                        session.run_id,
                        session.epoch,
                        "versions",
                        "internal",
                        self._versions,
                    )

    async def _read(
        self,
        action: Callable[[], Awaitable[ReadResult]],
        *,
        kind="qdrant",
        identity=None,
        encode=None,
        decode=None,
    ) -> ReadResult:
        self._ensure_active()
        session = current_session()
        if self._require_execution and session is None:
            raise ExecutionStopped("execution_context_required")
        if session is not None:
            return await session.tool(
                kind, identity, action, encode=encode, decode=decode
            )
        try:
            return await action()
        except ResponseHandlingException as error:
            if not isinstance(
                error.source,
                (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError),
            ):
                raise
        # Only retry idempotent transport failures, with the same frozen filter.
        # Cancellation and the enclosing run deadline still interrupt this read.
        self._ensure_active()
        return await action()

    async def _search(
        self, task: ResearchTask, registry: EvidenceRegistry
    ) -> list[InternalEvidence]:
        self._ensure_active()
        if not task.internal_query.strip():
            raise ValueError("empty_internal_query")
        await self._local(self._prepare_repository)
        self._ensure_active()
        repository, versions = self._repository, self._versions or []
        if repository is None:
            raise RuntimeError("internal_repository_unavailable")
        if not versions:
            return []
        if self._client is None:
            self.settings.require_qdrant()
            self._client = self._client_factory(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                cloud_inference=True,
                timeout=20,
                check_compatibility=False,
            )
        client = self._client
        info = await self._read(
            lambda: client.get_collection(self.settings.qdrant_collection),
            kind="qdrant_schema",
            identity=self.settings.qdrant_collection,
            encode=lambda value: value.model_dump(mode="json"),
            decode=models.CollectionInfo.model_validate,
        )
        self._ensure_active()
        vectors = info.config.params.vectors
        vector = vectors.get(VECTOR_NAME) if isinstance(vectors, dict) else None
        if (
            vector is None
            or vector.size != VECTOR_SIZE
            or vector.distance != models.Distance.COSINE
        ):
            raise IntegrityError("internal_collection_schema_mismatch")
        response = await self._read(
            lambda: client.query_points(
                self.settings.qdrant_collection,
                query=models.Document(
                    text=f"query: {task.internal_query.strip()}",
                    model=self.settings.embedding_model,
                ),
                using=VECTOR_NAME,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="version_id", match=models.MatchAny(any=versions)
                        )
                    ]
                ),
                limit=8,
                with_payload=True,
            ),
            identity={
                "collection": self.settings.qdrant_collection,
                "query": task.internal_query.strip(),
                "versions": versions,
                "model": self.settings.embedding_model,
            },
            encode=lambda value: value.model_dump(mode="json"),
            decode=QueryResponse.model_validate,
        )
        # Even a client that suppresses cancellation must not register late data.
        self._ensure_active()
        records = await self._local(
            lambda: self._records(repository, versions, response, registry.run_id)
        )
        self._ensure_active()
        await self._local(lambda: self._register_records(registry, records))
        self._ensure_active()
        return records

    def _records(
        self,
        repository: KnowledgeBase,
        versions: list[str],
        response: QueryResponse,
        run_id: str,
    ) -> list[InternalEvidence]:
        records: list[InternalEvidence] = []
        for point in response.points:
            chunk = repository.catalog.get_chunk(str(point.id))
            repository._verify_hit(chunk, versions, point.payload or {})
            digest = file_hash(chunk.snapshot_path)
            if digest != repository.catalog.content_hash(chunk.version_id):
                raise ValueError("internal_snapshot_hash_mismatch")
            evidence = InternalEvidence(
                **chunk.model_dump(),
                evidence_id=f"internal:{chunk.chunk_id}",
                run_id=run_id,
                content_hash=digest,
            )
            records.append(evidence)
        # Validate every hit before publishing any records from this collection.
        return records

    def _register_records(
        self, registry: EvidenceRegistry, records: list[InternalEvidence]
    ) -> None:
        for evidence in records:
            if self._cancelled.is_set():
                return
            registry.register(evidence)

    async def aclose(self) -> None:
        """Close cloud resources asynchronously and local resources off-loop."""
        self._closed = True
        self._cancelled.set()
        client, self._client = self._client, None
        repository, self._repository = self._repository, None
        try:
            if client is not None:
                await client.close()
        finally:
            if repository is not None:
                await self._local(repository.close)
