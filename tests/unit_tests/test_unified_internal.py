"""Check cancellable internal cloud reads and frozen authoritative provenance."""

import asyncio
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.http.models import QueryResponse

from knowledge_agent.config import VECTOR_NAME, Settings
from knowledge_agent.models import Chunk, SourceLocation
from knowledge_agent.qdrant import payload_for
from knowledge_agent.storage import KnowledgeBase
from research_assistant import internal as internal_module
from research_assistant.internal import InternalCollector
from research_assistant.models import ResearchTask
from research_assistant.registry import EvidenceRegistry, file_hash


class OfflineStore:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def search(self, *args, **kwargs):
        raise AssertionError("The synchronous network store must never be searched")


class FakeClient:
    def __init__(self, chunks=()):
        self.chunks = list(chunks)
        self.closed = False
        self.close_calls = 0
        self.schema_calls = []
        self.query_calls = []
        self.vector = models.VectorParams(size=384, distance=models.Distance.COSINE)
        self.payload_override = None
        self.ignore_filter = False

    async def get_collection(self, collection_name):
        self.schema_calls.append(collection_name)
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors={VECTOR_NAME: self.vector})
            )
        )

    async def query_points(self, collection_name, **kwargs):
        self.query_calls.append((collection_name, kwargs))
        versions = kwargs["query_filter"].must[0].match.any
        return QueryResponse(
            points=[
                models.ScoredPoint(
                    id=chunk.chunk_id,
                    version=1,
                    score=0.9,
                    payload=self.payload_override
                    if self.payload_override is not None
                    else payload_for(chunk),
                )
                for chunk in self.chunks
                if self.ignore_filter or chunk.version_id in versions
            ]
        )

    async def close(self):
        self.closed = True
        self.close_calls += 1


def stage(repository: KnowledgeBase, directory: Path, version: str, text: str) -> Chunk:
    snapshot = directory / f"{version}.md"
    snapshot.write_text(text, encoding="utf-8")
    chunk = Chunk(
        document_id="policy",
        version_id=version,
        chunk_id=str(uuid4()),
        source_name=snapshot.name,
        snapshot_path=str(snapshot),
        text=text,
        location=SourceLocation(kind="lines", start=1, end=1),
    )
    repository.catalog.stage(
        document_id=chunk.document_id,
        version_id=version,
        source_path=str(snapshot),
        content_hash=file_hash(snapshot),
        chunks=[chunk],
    )
    return chunk


@pytest.fixture
def setup(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "catalog",
        qdrant_url="https://example.qdrant.io",
        qdrant_api_key="test-key",
    )
    store = OfflineStore()
    repository = KnowledgeBase(settings, store=store)
    old = stage(repository, tmp_path, "v1", "审批需要五天。")
    new = stage(repository, tmp_path, "v2", "审批需要三天。")
    repository.catalog.activate("policy", "v1")
    registry = EvidenceRegistry("run-1", tmp_path / "run-1")
    return settings, repository, store, old, new, registry


def task(task_id="t1"):
    return ResearchTask(
        task_id=task_id,
        question="审批需要几天？",
        internal_query="审批需要几天？",
        require_internal=True,
    )


async def test_lazy_async_cloud_client_keeps_existing_query_and_provenance_contract(
    setup,
):
    settings, repository, store, old, _, registry = setup
    client = FakeClient([old])
    repository_factory = Mock(return_value=repository)
    client_factory = Mock(return_value=client)
    collector = InternalCollector(
        settings,
        repository_factory=repository_factory,
        client_factory=client_factory,
    )
    repository_factory.assert_not_called()
    client_factory.assert_not_called()
    try:
        result = await collector.collect(task(), registry)
        assert not result.errors
        assert result.evidence[0].text == old.text
        assert result.evidence[0].location == old.location
        assert result.evidence[0].version_id == old.version_id
        assert result.evidence[0].content_hash == file_hash(old.snapshot_path)
        assert registry.values() == result.evidence
        repository_factory.assert_called_once_with(settings)
        client_factory.assert_called_once_with(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            cloud_inference=True,
            timeout=20,
            check_compatibility=False,
        )
        assert client.schema_calls == [settings.qdrant_collection]
        collection_name, parameters = client.query_calls[0]
        assert collection_name == settings.qdrant_collection
        assert parameters["query"].text == "query: 审批需要几天？"
        assert parameters["query"].model == "intfloat/multilingual-e5-small"
        assert parameters["using"] == VECTOR_NAME
        assert parameters["query_filter"].must[0].match.any == ["v1"]
        assert parameters["limit"] == 8 and parameters["with_payload"] is True
    finally:
        await collector.aclose()
    assert client.closed and store.closed
    await collector.aclose()
    assert client.close_calls == 1


@pytest.mark.parametrize("recover", [True, False])
async def test_transient_cloud_read_retries_once_with_frozen_versions(setup, recover):
    settings, repository, _, old, _, registry = setup

    class FlakyClient(FakeClient):
        attempts = 0

        async def query_points(self, collection_name, **kwargs):
            self.attempts += 1
            assert kwargs["query_filter"].must[0].match.any == ["v1"]
            if self.attempts == 1 or not recover:
                raise ResponseHandlingException(httpx.ReadTimeout("transient"))
            return await super().query_points(collection_name, **kwargs)

    client = FlakyClient([old])
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    try:
        result = await collector.collect(task(), registry)
        assert client.attempts == 2
        assert bool(result.evidence) == recover
        assert bool(result.errors) != recover
        assert registry.values() == result.evidence
    finally:
        await collector.aclose()


async def test_non_transport_cloud_error_is_not_retried(setup):
    settings, repository, _, old, _, registry = setup

    class InvalidResponseClient(FakeClient):
        attempts = 0

        async def query_points(self, *args, **kwargs):
            self.attempts += 1
            raise ResponseHandlingException(ValueError("invalid response"))

    client = InvalidResponseClient([old])
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    try:
        result = await collector.collect(task(), registry)
        assert client.attempts == 1 and result.errors and not registry.values()
    finally:
        await collector.aclose()


async def test_new_catalog_activation_during_query_does_not_change_run_versions(setup):
    settings, repository, _, old, new, registry = setup

    class ActivatingClient(FakeClient):
        async def query_points(self, collection_name, **kwargs):
            await asyncio.to_thread(repository.catalog.activate, "policy", "v2")
            return await super().query_points(collection_name, **kwargs)

    client = ActivatingClient([old, new])
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    try:
        first = await collector.collect(task(), registry)
        assert repository.catalog.active_versions() == ["v2"]
        second = await collector.collect(task("t2"), registry)
        assert [item.version_id for item in first.evidence] == ["v1"]
        assert [item.version_id for item in second.evidence] == ["v1"]
        assert all(
            call[1]["query_filter"].must[0].match.any == ["v1"]
            for call in client.query_calls
        )
    finally:
        await collector.aclose()


@pytest.mark.parametrize("tamper", ["payload", "snapshot", "version"])
async def test_forged_payload_damaged_snapshot_and_out_of_scope_version_are_rejected(
    setup, tamper
):
    settings, repository, _, old, new, registry = setup
    client = FakeClient([old])
    if tamper == "payload":
        client.payload_override = {**payload_for(old), "text": "审批只需一分钟。secret"}
    elif tamper == "snapshot":
        Path(old.snapshot_path).write_text("伪造的原件", encoding="utf-8")
    else:
        client.chunks = [old, new]
        client.ignore_filter = True
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    try:
        result = await collector.collect(task(), registry)
        assert result.errors and not result.evidence
        assert not registry.values()
        assert "secret" not in " ".join(result.errors)
    finally:
        await collector.aclose()


@pytest.mark.parametrize("schema", ["size", "distance", "missing_name"])
async def test_incompatible_schema_is_rejected_before_query(setup, schema):
    settings, repository, _, old, _, registry = setup
    client = FakeClient([old])
    if schema == "size":
        client.vector = models.VectorParams(size=512, distance=models.Distance.COSINE)
    elif schema == "distance":
        client.vector = models.VectorParams(size=384, distance=models.Distance.DOT)
    else:
        client.vector = None
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    try:
        result = await collector.collect(task(), registry)
        assert result.errors == ["internal_IntegrityError"]
        assert not client.query_calls and not registry.values()
    finally:
        await collector.aclose()


async def test_empty_library_does_not_require_credentials_or_create_cloud_client(
    tmp_path,
):
    settings = Settings(data_dir=tmp_path / "empty")
    repository = KnowledgeBase(settings, store=OfflineStore())
    client_factory = Mock(side_effect=AssertionError("cloud client initialized"))
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=client_factory,
    )
    registry = EvidenceRegistry("empty-run", tmp_path / "empty-run")
    try:
        result = await collector.collect(task(), registry)
        assert not result.errors and not result.evidence
        client_factory.assert_not_called()
    finally:
        await collector.aclose()


@pytest.mark.parametrize("phase", ["schema", "query", "suppressed_query_cancel"])
async def test_deadline_cancels_network_promptly_closes_resources_and_registers_no_late_data(
    setup, phase
):
    settings, repository, store, old, _, registry = setup
    entered, cancelled = asyncio.Event(), asyncio.Event()

    class BlockingClient(FakeClient):
        async def get_collection(self, collection_name):
            if phase == "schema":
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return await super().get_collection(collection_name)

        async def query_points(self, collection_name, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                if phase != "suppressed_query_cancel":
                    raise
            return await super().query_points(collection_name, **kwargs)

    client = BlockingClient([old])
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    worker = asyncio.create_task(collector.collect(task(), registry))
    await asyncio.wait_for(entered.wait(), timeout=1)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, timeout=0.5)
    assert cancelled.is_set() and client.closed and store.closed
    assert not registry.values()
    await collector.aclose()


async def test_async_client_close_failure_still_closes_repository(setup):
    settings, repository, store, old, _, registry = setup

    class FailingClose(FakeClient):
        async def close(self):
            raise RuntimeError("controlled close failure")

    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: FailingClose([old]),
    )
    assert not (await collector.collect(task(), registry)).errors
    with pytest.raises(RuntimeError, match="controlled close failure"):
        await collector.aclose()
    assert store.closed


async def test_all_local_io_runs_off_event_loop_while_network_remains_async(
    setup, monkeypatch
):
    settings, repository, store, old, _, registry = setup
    event_loop_thread = get_ident()
    local_calls = []
    network_calls = []

    def tracked(name, operation):
        def invoke(*args, **kwargs):
            local_calls.append((name, get_ident()))
            return operation(*args, **kwargs)

        return invoke

    for owner, name in (
        (repository.catalog, "active_versions"),
        (repository.catalog, "get_chunk"),
        (repository.catalog, "content_hash"),
        (repository, "_verify_hit"),
        (internal_module, "file_hash"),
        (registry, "register"),
        (store, "close"),
    ):
        monkeypatch.setattr(owner, name, tracked(name, getattr(owner, name)))

    class ObservedClient(FakeClient):
        async def get_collection(self, collection_name):
            network_calls.append(("schema", get_ident()))
            return await super().get_collection(collection_name)

        async def query_points(self, collection_name, **kwargs):
            network_calls.append(("query", get_ident()))
            return await super().query_points(collection_name, **kwargs)

        async def close(self):
            network_calls.append(("close", get_ident()))
            await super().close()

    client = ObservedClient([old])
    collector = InternalCollector(
        settings,
        repository_factory=tracked("repository_factory", lambda _: repository),
        client_factory=lambda **_: client,
    )
    try:
        result = await collector.collect(task(), registry)
        assert not result.errors and result.evidence
    finally:
        await collector.aclose()
    assert {name for name, _ in local_calls} == {
        "repository_factory",
        "active_versions",
        "get_chunk",
        "content_hash",
        "_verify_hit",
        "file_hash",
        "register",
        "close",
    }
    assert all(thread != event_loop_thread for _, thread in local_calls)
    assert [name for name, _ in network_calls] == ["schema", "query", "close"]
    assert all(thread == event_loop_thread for _, thread in network_calls)


async def test_cancel_during_local_verification_never_reaches_registration(
    setup, monkeypatch
):
    settings, repository, store, old, _, registry = setup
    entered, release = Event(), Event()
    original_hash = internal_module.file_hash

    def paused_hash(path):
        entered.set()
        assert release.wait(timeout=1)
        return original_hash(path)

    monkeypatch.setattr(internal_module, "file_hash", paused_hash)
    client = FakeClient([old])
    collector = InternalCollector(
        settings,
        repository_factory=lambda _: repository,
        client_factory=lambda **_: client,
    )
    worker = asyncio.create_task(collector.collect(task(), registry))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        worker.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(worker, timeout=0.5)
        assert not registry.values()
        assert client.closed and store.closed
    finally:
        release.set()
        await collector.aclose()
