from types import SimpleNamespace

import pytest
from qdrant_client.models import CreateAliasOperation, DeleteAliasOperation

from src.chunking.models import Chunk
from src.qdrant.qdrant import QdrantService
from src.services.vectore_store import VectorStore


class RecordingQdrantService:
    def __init__(self):
        self.created = []
        self.upserts = []
        self.published = []
        self.deleted = []

    def create_collection(self, collection_name, vector_size=None):
        self.created.append(collection_name)

    def build_points(self, chunks, embeddings):
        return [
            SimpleNamespace(id=index, payload={"text": chunk.text})
            for index, chunk in enumerate(chunks)
        ]

    def upsert_points(self, collection_name, points):
        self.upserts.append((collection_name, points))

    def publish_collection(self, collection_name, staging_collection):
        self.published.append((collection_name, staging_collection))

    def delete_collection(self, collection_name):
        self.deleted.append(collection_name)


class BatchEmbeddingService:
    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def get_embeddings(self, texts, **kwargs):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("embedding failed")
        return [[0.1, 0.2] for _ in texts]


def _chunks(count):
    return [Chunk(text=f"chunk {index}", metadata={}) for index in range(count)]


def test_store_embeddings_publishes_only_after_every_batch_is_indexed():
    qdrant = RecordingQdrantService()
    store = VectorStore(BatchEmbeddingService(), qdrant)

    stored = store.store_embeddings("repo", _chunks(3), batch_size=1)

    assert stored == 3
    assert len(qdrant.created) == 1
    staging_collection = qdrant.created[0]
    assert staging_collection != "repo"
    assert all(
        collection_name == staging_collection
        for collection_name, _ in qdrant.upserts
    )
    assert qdrant.published == [("repo", staging_collection)]
    assert qdrant.deleted == []


def test_store_embeddings_discards_staging_collection_when_a_later_batch_fails():
    qdrant = RecordingQdrantService()
    store = VectorStore(BatchEmbeddingService(fail_on_call=2), qdrant)

    with pytest.raises(RuntimeError):
        store.store_embeddings("repo", _chunks(2), batch_size=1)

    assert len(qdrant.created) == 1
    staging_collection = qdrant.created[0]
    assert [name for name, _ in qdrant.upserts] == [staging_collection]
    assert qdrant.published == []
    assert qdrant.deleted == [staging_collection]


class RecordingAliasClient:
    def __init__(self, aliases=None, collections=None, fail_alias_updates=False):
        self.aliases = dict(aliases or {})
        self.collections = set(collections or ())
        self.fail_alias_updates = fail_alias_updates
        self.operations = []
        self.deleted = []

    def get_aliases(self):
        return SimpleNamespace(
            aliases=[
                SimpleNamespace(
                    alias_name=alias_name,
                    collection_name=collection_name,
                )
                for alias_name, collection_name in self.aliases.items()
            ]
        )

    def update_collection_aliases(self, change_aliases_operations):
        if self.fail_alias_updates:
            raise RuntimeError("alias update failed")
        self.operations = list(change_aliases_operations)
        for operation in self.operations:
            if isinstance(operation, DeleteAliasOperation):
                self.aliases.pop(operation.delete_alias.alias_name, None)
            elif isinstance(operation, CreateAliasOperation):
                self.aliases[operation.create_alias.alias_name] = (
                    operation.create_alias.collection_name
                )

    def collection_exists(self, collection_name):
        return (
            collection_name in self.collections
            or collection_name in self.aliases
        )

    def delete_collection(self, collection_name):
        self.collections.discard(collection_name)
        self.deleted.append(collection_name)


def test_publish_collection_swaps_aliases_and_removes_the_previous_collection():
    client = RecordingAliasClient(
        aliases={"repo": "old"},
        collections={"old", "staging"},
    )
    service = QdrantService(client)

    service.publish_collection("repo", "staging")

    assert len(client.operations) == 2
    assert isinstance(client.operations[0], DeleteAliasOperation)
    assert isinstance(client.operations[1], CreateAliasOperation)
    assert client.operations[1].create_alias.alias_name == "repo"
    assert client.operations[1].create_alias.collection_name == "staging"
    assert client.deleted == ["old"]


def test_publish_collection_creates_alias_for_first_index():
    client = RecordingAliasClient(collections={"staging"})
    service = QdrantService(client)

    service.publish_collection("repo", "staging")

    assert len(client.operations) == 1
    assert isinstance(client.operations[0], CreateAliasOperation)
    assert client.operations[0].create_alias.alias_name == "repo"
    assert client.operations[0].create_alias.collection_name == "staging"
    assert client.deleted == []


def test_publish_collection_replaces_legacy_real_collection_with_alias():
    client = RecordingAliasClient(collections={"repo", "staging"})
    service = QdrantService(client)

    service.publish_collection("repo", "staging")

    # The legacy collection must stay reachable until its replacement alias
    # exists, so the alias is created first and the collection removed after.
    assert client.aliases == {"repo__current": "staging"}
    assert client.deleted == ["repo"]
    assert len(client.operations) == 1
    assert isinstance(client.operations[0], CreateAliasOperation)
    assert client.operations[0].create_alias.alias_name == "repo__current"
    assert client.operations[0].create_alias.collection_name == "staging"


def test_failed_legacy_migration_keeps_the_previous_collection_searchable():
    client = RecordingAliasClient(
        collections={"repo", "staging"},
        fail_alias_updates=True,
    )
    service = QdrantService(client)

    with pytest.raises(RuntimeError):
        service.publish_collection("repo", "staging")

    assert "repo" in client.collections
    assert client.deleted == []
    assert client.aliases == {}


def test_resolve_collection_name_finds_aliases_and_legacy_collections():
    client = RecordingAliasClient(
        aliases={"repo__current": "staging", "legacy": "staging"},
        collections={"unmigrated"},
    )
    service = QdrantService(client)

    assert service.resolve_collection_name("repo") == "repo__current"
    assert service.resolve_collection_name("legacy") == "legacy"
    assert service.resolve_collection_name("unmigrated") == "unmigrated"
    assert service.resolve_collection_name("missing") is None
