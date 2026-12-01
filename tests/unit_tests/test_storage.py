"""Protect version publication and source integrity without cloud calls."""

from pathlib import Path
from uuid import UUID

import pytest

from knowledge_agent.catalog import IntegrityError
from knowledge_agent.config import ConfigurationError, Settings
from knowledge_agent.models import Chunk
from knowledge_agent.qdrant import RemoteError, payload_for
from knowledge_agent.storage import KnowledgeBase


class Encoding:
    def __init__(self, text: str) -> None:
        self.offsets = [(index, index + 1) for index in range(len(text))]


class CharacterTokenizer:
    def encode(self, sequence: str, *, add_special_tokens: bool = False) -> Encoding:
        return Encoding(sequence)


class MemoryStore:
    def __init__(self) -> None:
        self.points: dict[str, Chunk] = {}
        self.fail = False
        self.closed = False
        self.payload_override: dict[str, object] | None = None
        self.unfiltered = False

    def upload(self, chunks: list[Chunk]) -> None:
        self.points[chunks[0].chunk_id] = chunks[0]
        if self.fail:
            raise RemoteError("simulated partial upload")
        self.points.update({chunk.chunk_id: chunk for chunk in chunks})

    def search(
        self, query: str, versions: list[str], *, limit: int
    ) -> list[tuple[str, float, dict[str, object]]]:
        return [
            (
                chunk.chunk_id,
                0.8,
                self.payload_override
                if self.payload_override is not None
                else payload_for(chunk),
            )
            for chunk in self.points.values()
            if self.unfiltered or chunk.version_id in versions
        ][:limit]

    def close(self) -> None:
        self.closed = True

    def verify(self, chunks: list[Chunk]) -> None:
        assert all(self.points.get(chunk.chunk_id) == chunk for chunk in chunks)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "catalog",
        qdrant_url="https://example.qdrant.io",
        qdrant_api_key="secret",
    )


def test_import_is_idempotent_and_persists_after_reopening(
    settings: Settings, tmp_path: Path
) -> None:
    source = tmp_path / "政策.md"
    source.write_text("员工可申请十天带薪年假。", encoding="utf-8")
    store = MemoryStore()
    with KnowledgeBase(
        settings, store=store, tokenizer=CharacterTokenizer()
    ) as repository:
        first = repository.ingest(source)
        second = repository.ingest(source)
        assert first.status == "indexed" and second.status == "unchanged"
        assert (
            first.version_id == second.version_id and len(store.points) == first.chunks
        )
        assert UUID(next(iter(store.points)))
    assert store.closed
    with KnowledgeBase(settings, store=store) as reopened:
        evidence = reopened.search("可以休几天假？")
        assert evidence[0].text == source.read_text(encoding="utf-8")
        assert evidence[0].version_id == first.version_id
        assert Path(evidence[0].snapshot_path).is_file()


def test_partial_update_never_replaces_old_version(
    settings: Settings, tmp_path: Path
) -> None:
    source = tmp_path / "政策.txt"
    source.write_text("年假十天。", encoding="utf-8")
    store = MemoryStore()
    with KnowledgeBase(
        settings, store=store, tokenizer=CharacterTokenizer()
    ) as repository:
        first = repository.ingest(source)
        source.write_text("年假十五天。" * 120, encoding="utf-8")
        store.fail = True
        with pytest.raises(RemoteError):
            repository.ingest(source)
        assert repository.catalog.active_versions() == [first.version_id]
        assert repository.search("假期")[0].text == "年假十天。"
        store.fail = False
        updated = repository.ingest(source)
        assert updated.version_id != first.version_id
        assert repository.catalog.active_versions() == [updated.version_id]
        assert all(
            item.version_id == updated.version_id for item in repository.search("假期")
        )
        assert any(
            chunk.version_id == first.version_id for chunk in store.points.values()
        )


@pytest.mark.parametrize("tamper", ["payload", "snapshot", "stale_version"])
def test_invalid_source_integrity_stops_retrieval(
    settings: Settings, tmp_path: Path, tamper: str
) -> None:
    source = tmp_path / "资料.md"
    source.write_text("额度为十万元。", encoding="utf-8")
    store = MemoryStore()
    with KnowledgeBase(
        settings, store=store, tokenizer=CharacterTokenizer()
    ) as repository:
        repository.ingest(source)
        chunk = next(iter(store.points.values()))
        if tamper == "payload":
            store.payload_override = {**payload_for(chunk), "text": "额度为一百万元。"}
        elif tamper == "snapshot":
            Path(chunk.snapshot_path).write_text("已被修改的原件", encoding="utf-8")
        else:
            source.write_text("额度为二十万元。", encoding="utf-8")
            repository.ingest(source)
            store.unfiltered = True
        with pytest.raises(IntegrityError):
            repository.search("额度是多少？")


def test_catalog_cannot_silently_switch_cloud_collection(settings: Settings) -> None:
    KnowledgeBase(settings, store=MemoryStore()).close()
    with pytest.raises(IntegrityError, match="绑定"):
        KnowledgeBase(
            settings.model_copy(update={"qdrant_collection": "another"}),
            store=MemoryStore(),
        )


def test_empty_library_does_not_call_remote_or_require_keys(tmp_path: Path) -> None:
    with KnowledgeBase(Settings(data_dir=tmp_path)) as repository:
        assert repository.search("有何政策？") == []


def test_invalid_document_does_not_publish(settings: Settings, tmp_path: Path) -> None:
    source = tmp_path / "binary.exe"
    source.write_bytes(b"not a document")
    with KnowledgeBase(
        settings, store=MemoryStore(), tokenizer=CharacterTokenizer()
    ) as repository:
        with pytest.raises(ValueError, match="Unsupported"):
            repository.ingest(source)
        assert repository.catalog.active_versions() == []


def test_safe_configuration_and_credentials(settings: Settings) -> None:
    assert "secret" not in repr(settings)
    with pytest.raises(ConfigurationError, match="QDRANT_URL"):
        Settings().require_qdrant()
    with pytest.raises(ConfigurationError, match="HTTPS"):
        settings.model_copy(
            update={"qdrant_url": "http://example.com"}
        ).require_qdrant()


@pytest.mark.parametrize(
    "value,expected", [(None, False), ("false", False), ("TRUE", True)]
)
def test_knowledge_tracing_requires_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    monkeypatch.setattr("knowledge_agent.config.load_dotenv", lambda _: None)
    monkeypatch.delenv("KNOWLEDGE_TRACING", raising=False)
    if value is not None:
        monkeypatch.setenv("KNOWLEDGE_TRACING", value)
    assert Settings.from_env().knowledge_tracing is expected


def test_invalid_tracing_setting_has_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("knowledge_agent.config.load_dotenv", lambda _: None)
    monkeypatch.setenv("KNOWLEDGE_TRACING", "invalid")
    with pytest.raises(ConfigurationError, match="KNOWLEDGE_TRACING"):
        Settings.from_env()
