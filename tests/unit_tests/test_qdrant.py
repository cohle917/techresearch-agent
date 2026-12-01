"""Check the cloud inference boundary without credentials or network calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import models

from knowledge_agent.catalog import IntegrityError
from knowledge_agent.config import VECTOR_NAME, Settings
from knowledge_agent.models import Chunk, SourceLocation
from knowledge_agent.qdrant import QdrantStore, RemoteError, payload_for


def store_with_client(*, compatible: bool = True) -> tuple[QdrantStore, Mock]:
    store = QdrantStore(
        Settings(qdrant_url="https://example.qdrant.io", qdrant_api_key="secret")
    )
    client = Mock()
    vector = models.VectorParams(
        size=384 if compatible else 512, distance=models.Distance.COSINE
    )
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors={VECTOR_NAME: vector})),
        payload_schema={
            "version_id": SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
        },
    )
    store._client = client
    return store, client


def test_incompatible_existing_collection_is_never_recreated() -> None:
    store, client = store_with_client(compatible=False)
    client.collection_exists.return_value = True
    with pytest.raises(IntegrityError):
        store.ensure_collection()
    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()


def test_search_uses_cloud_document_and_active_version_filter() -> None:
    store, client = store_with_client()
    client.query_points.return_value = SimpleNamespace(points=[])
    assert store.search("年假多少天？", ["v2"], limit=8) == []
    parameters = client.query_points.call_args.kwargs
    assert parameters["query"].text == "query: 年假多少天？"
    assert parameters["query"].model == "intfloat/multilingual-e5-small"
    assert parameters["query_filter"].must[0].match.any == ["v2"]
    assert parameters["limit"] == 8


def test_upload_waits_and_checks_authoritative_payload() -> None:
    store, client = store_with_client()
    chunk = Chunk(
        document_id="d",
        version_id="v",
        chunk_id="28ddc136-34ef-4b8b-a75d-437a749731e3",
        source_name="a.txt",
        snapshot_path="/private/a.txt",
        text="年假十天",
        location=SourceLocation(kind="lines"),
    )
    client.retrieve.return_value = [
        SimpleNamespace(
            id=chunk.chunk_id,
            payload=payload_for(chunk),
            vector={VECTOR_NAME: [0.1] * 384},
        )
    ]
    store.upload([chunk])
    assert client.upsert.call_args.kwargs["wait"] is True
    point = client.upsert.call_args.args[1][0]
    assert point.vector[VECTOR_NAME].text == "passage: 年假十天"
    assert "snapshot_path" not in point.payload
    client.retrieve.return_value = []
    with pytest.raises(IntegrityError):
        store.upload([chunk])


def test_retry_repairs_interrupted_filter_index_creation() -> None:
    store, client = store_with_client()
    client.get_collection.return_value.payload_schema = {}
    store.ensure_collection()
    client.create_payload_index.assert_called_once()
    client.create_collection.assert_not_called()


def test_doctor_detects_missing_version_filter_index() -> None:
    store, client = store_with_client()
    client.get_collection.return_value.payload_schema = {}
    assert store.doctor()["status"] == "needs_initialization"
    client.query_points.assert_not_called()


def test_doctor_does_not_create_collection() -> None:
    store, client = store_with_client()
    client.collection_exists.return_value = False
    assert store.doctor()["status"] == "needs_initialization"
    client.create_collection.assert_not_called()
    client.query_points.assert_not_called()


def test_cloud_mode_never_falls_back_to_local_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor = Mock()
    monkeypatch.setattr("knowledge_agent.qdrant.QdrantClient", constructor)
    store = QdrantStore(
        Settings(qdrant_url="https://example.qdrant.io", qdrant_api_key="secret")
    )
    assert store.client is constructor.return_value
    assert constructor.call_args.kwargs["cloud_inference"] is True


def test_external_validation_error_does_not_expose_request_text() -> None:
    store, client = store_with_client()
    client.query_points.side_effect = ValueError("sensitive document and key")
    with pytest.raises(RemoteError) as caught:
        store.search("question", ["v1"], limit=8)
    assert "sensitive" not in str(caught.value)


def test_payload_only_point_is_not_a_complete_upload() -> None:
    store, client = store_with_client()
    chunk = Chunk(
        document_id="d",
        version_id="v",
        chunk_id="28ddc136-34ef-4b8b-a75d-437a749731e3",
        source_name="a.txt",
        snapshot_path="/a.txt",
        text="年假十天",
        location=SourceLocation(kind="lines"),
    )
    client.retrieve.return_value = [
        SimpleNamespace(id=chunk.chunk_id, payload=payload_for(chunk), vector={})
    ]
    with pytest.raises(IntegrityError):
        store.upload([chunk])
