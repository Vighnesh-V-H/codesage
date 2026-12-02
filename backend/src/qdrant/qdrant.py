from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    MatchTextAny,
    PointStruct,
    QueryRequest,
    ScoredPoint,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
    VectorParams,
)

from src.chunking.models import Chunk
from src.qdrant.text_search import query_terms, rank_text_candidates

logger = logging.getLogger(__name__)

_CURRENT_COLLECTION_ALIAS_SUFFIX = "__current"


class QdrantService:
    def __init__(self, client: QdrantClient) -> None:
        self.client = client
        self._text_indexed_collections: set[str] = set()
        self._text_index_failed_collections: set[str] = set()

    def create_collection(
        self,
        collection_name: str,
        vector_size: int | None = None,
    ) -> None:
        logger.info(
            "Checking collection '%s'.",
            collection_name,
        )

        exists = self.client.collection_exists(collection_name=collection_name)

        if exists:
            logger.info(
                "Collection '%s' already exists.",
                collection_name,
            )
            if vector_size is not None:
                collection = self.client.get_collection(collection_name)
                configured_vectors = collection.config.params.vectors
                existing_size = getattr(configured_vectors, "size", None)
                if existing_size is not None and existing_size != vector_size:
                    raise ValueError(
                        f"Collection '{collection_name}' has vector size "
                        f"{existing_size}, but the current embedding size is "
                        f"{vector_size}. Use a versioned collection and re-embed."
                    )
            self.ensure_text_index(collection_name)
            return

        if vector_size is None:
            logger.error(
                "Cannot create collection '%s': vector_size is None.",
                collection_name,
            )
            raise ValueError("vector_size cannot be None")

        logger.info(
            "Creating collection '%s' (vector_size=%d).",
            collection_name,
            vector_size,
        )

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
            on_disk_payload=True,
        )

        logger.info(
            "Collection '%s' created successfully.",
            collection_name,
        )
        self.ensure_text_index(collection_name)

    def ensure_text_index(self, collection_name: str) -> bool:
        """Ensure Qdrant can use its indexed full-text filter for lexical retrieval."""
        if collection_name in self._text_indexed_collections:
            return True
        if collection_name in self._text_index_failed_collections:
            return False

        try:
            collection = self.client.get_collection(collection_name)
            payload_schema = getattr(collection, "payload_schema", None) or {}
            if "text" in payload_schema:
                self._text_indexed_collections.add(collection_name)
                return True
        except Exception:
            logger.debug(
                "Could not inspect the payload schema for '%s'.",
                collection_name,
                exc_info=True,
            )

        create_index = getattr(self.client, "create_payload_index", None)
        if create_index is None:
            logger.debug("Qdrant client does not support payload text indexes.")
            self._text_index_failed_collections.add(collection_name)
            return False

        try:
            create_index(
                collection_name=collection_name,
                field_name="text",
                field_schema=TextIndexParams(
                    type=TextIndexType.TEXT,
                    tokenizer=TokenizerType.WORD,
                    min_token_len=1,
                    max_token_len=64,
                    lowercase=True,
                    ascii_folding=True,
                    enable_hnsw=True,
                ),
                wait=True,
            )
            self._text_indexed_collections.add(collection_name)
            logger.info("Ensured full-text payload index for '%s'.", collection_name)
            return True
        except Exception:
            # Index creation is an optimization; dense retrieval must remain usable
            # if the Qdrant deployment disallows text indexing.
            logger.warning(
                "Could not create Qdrant text index for '%s'; lexical search is disabled.",
                collection_name,
                exc_info=True,
            )
            self._text_index_failed_collections.add(collection_name)
            return False

    def search_text_points(
        self,
        collection_name: str,
        query: str,
        query_vector: list[float],
        top_k: int = 50,
    ) -> list[ScoredPoint] | None:
        """Retrieve word-ranked matches, or ``None`` when text search is unavailable."""
        if not query.strip():
            return []

        if not self.ensure_text_index(collection_name):
            return None

        terms = query_terms(query)
        if not terms:
            return []

        # Query each term independently so a common word cannot consume every
        # candidate slot before a rare identifier is considered. The union is
        # then ranked by BM25 word matches rather than dense similarity.
        per_term_limit = max(10, min(top_k, 50))
        try:
            batch_query = getattr(self.client, "query_batch_points", None)
            if batch_query is not None:
                responses = batch_query(
                    collection_name=collection_name,
                    requests=[
                        QueryRequest(
                            query=query_vector,
                            filter=Filter(
                                must=[
                                    FieldCondition(
                                        key="text",
                                        match=MatchText(text=term),
                                    )
                                ]
                            ),
                            limit=per_term_limit,
                            with_payload=True,
                            with_vector=False,
                        )
                        for term in terms
                    ],
                )
                candidates = [
                    point
                    for response in responses
                    for point in response.points
                ]
            else:
                response = self.client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    query_filter=Filter(
                        must=[
                            FieldCondition(
                                key="text",
                                match=MatchTextAny(text_any=query[:2048]),
                            )
                        ]
                    ),
                    limit=max(top_k, per_term_limit * len(terms)),
                    with_payload=True,
                    with_vectors=False,
                )
                candidates = response.points
        except Exception:
            logger.warning(
                "Qdrant indexed lexical search failed for '%s'; using the BM25 fallback.",
                collection_name,
                exc_info=True,
            )
            return None

        deduplicated: dict[object, ScoredPoint] = {}
        for point in candidates:
            if (point.payload or {}).get("text"):
                deduplicated.setdefault(point.id, point)

        return rank_text_candidates(
            query,
            list(deduplicated.values()),
            top_k,
        )

    def publish_collection(
        self,
        collection_name: str,
        staging_collection: str,
    ) -> None:
        """Atomically expose a fully indexed staging collection under a stable name."""
        alias_targets = self._alias_targets()
        published_alias = self._published_alias_name(
            collection_name,
            alias_targets,
        )

        if published_alias in alias_targets:
            previous_collection = alias_targets[published_alias]
            self._update_aliases(
                [
                    DeleteAliasOperation(
                        delete_alias=DeleteAlias(alias_name=published_alias)
                    ),
                    CreateAliasOperation(
                        create_alias=CreateAlias(
                            collection_name=staging_collection,
                            alias_name=published_alias,
                        )
                    ),
                ]
            )
            if previous_collection != staging_collection:
                self._delete_collection_quietly(
                    previous_collection,
                    f"previous collection for '{published_alias}'",
                )
        else:
            self._update_aliases(
                [
                    CreateAliasOperation(
                        create_alias=CreateAlias(
                            collection_name=staging_collection,
                            alias_name=published_alias,
                        )
                    )
                ]
            )

        if published_alias != collection_name:
            # A legacy real collection is still reachable as a fallback until
            # the alias above exists. It is safe to remove it only now.
            self._delete_collection_quietly(
                collection_name,
                f"legacy collection for '{published_alias}'",
            )

    def resolve_collection_name(self, collection_name: str) -> str | None:
        """Return the live collection or alias for a repository's collection name."""
        alias_targets = self._alias_targets()
        current_alias = self._current_alias_name(collection_name)
        if current_alias in alias_targets:
            return current_alias
        if collection_name in alias_targets:
            return collection_name
        if self.client.collection_exists(collection_name=collection_name):
            return collection_name
        return None

    def delete_collection(self, collection_name: str) -> None:
        self._delete_collection_if_exists(collection_name)

    @staticmethod
    def _current_alias_name(collection_name: str) -> str:
        return f"{collection_name}{_CURRENT_COLLECTION_ALIAS_SUFFIX}"

    def _published_alias_name(
        self,
        collection_name: str,
        alias_targets: dict[str, str],
    ) -> str:
        current_alias = self._current_alias_name(collection_name)
        if current_alias in alias_targets:
            return current_alias
        if collection_name in alias_targets:
            return collection_name
        if self.client.collection_exists(collection_name=collection_name):
            # A real collection already owns the stable name. Publish through
            # a separate alias so the old index remains reachable until the
            # replacement alias exists.
            return current_alias
        return collection_name

    def _delete_collection_quietly(
        self,
        collection_name: str,
        description: str,
    ) -> None:
        try:
            self._delete_collection_if_exists(collection_name)
        except Exception:
            logger.warning(
                "Could not delete %s '%s'.",
                description,
                collection_name,
                exc_info=True,
            )

    def _alias_targets(self) -> dict[str, str]:
        get_aliases = getattr(self.client, "get_aliases", None)
        if get_aliases is None:
            return {}
        response = get_aliases()
        return {
            alias.alias_name: alias.collection_name
            for alias in response.aliases
        }

    def _update_aliases(
        self,
        operations: Sequence[CreateAliasOperation | DeleteAliasOperation],
    ) -> None:
        update_aliases = getattr(self.client, "update_collection_aliases", None)
        if update_aliases is None:
            raise RuntimeError("Qdrant client does not support collection aliases")
        update_aliases(change_aliases_operations=operations)

    def _delete_collection_if_exists(self, collection_name: str) -> None:
        try:
            if self.client.collection_exists(collection_name=collection_name):
                self.client.delete_collection(collection_name=collection_name)
        finally:
            self._text_indexed_collections.discard(collection_name)
            self._text_index_failed_collections.discard(collection_name)

    def build_points(
        self,
        chunks: Iterable[Chunk],
        embeddings: list[list[float]],
    ) -> list[PointStruct]:
        logger.info("Building Qdrant points.")

        points: list[PointStruct] = []

        embedding_count = len(embeddings)
        logger.info("Received %d embeddings.", embedding_count)

        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            metadata = dict(chunk.metadata)

            payload = {
                "text": chunk.text,
                **metadata,
            }

            try:
                json.dumps(payload)
            except TypeError:
                logger.exception(
                    "Payload for point %d is not JSON serializable.",
                    idx,
                )
                raise

            point_id = self._coerce_point_id(
                metadata.get("hash") or metadata.get("content_hash"),
                idx,
            )
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload,
            )

            if idx == 0:
                logger.info("First point summary:")
                logger.info("  id=%s", point.id)
                logger.info("  vector_dimension=%d", len(embedding))
                logger.info(
                    "  payload_keys=%s",
                    sorted(payload.keys()),
                )

            points.append(point)

        logger.info(
            "Built %d Qdrant points.",
            len(points),
        )

        if len(points) != embedding_count:
            logger.warning(
                "Built %d points from %d embeddings. "
                "The chunks iterable may have produced fewer items.",
                len(points),
                embedding_count,
            )

        return points

    @staticmethod
    def _coerce_point_id(raw_id, fallback_idx):
        if isinstance(raw_id, int) and 0 <= raw_id < 2**64:
            return raw_id

        if isinstance(raw_id, str):
            normalized = raw_id.strip()
            if not normalized:
                return fallback_idx
            try:
                return str(uuid.UUID(normalized))
            except ValueError:
                return str(uuid.uuid5(uuid.NAMESPACE_DNS, normalized))

        return fallback_idx

    def upsert_points(
        self,
        collection_name: str,
        points: list[PointStruct],
    ) -> None:
        logger.info(
            "Starting upsert into '%s'.",
            collection_name,
        )

        point_count = len(points)

        logger.info(
            "Points to insert: %d",
            point_count,
        )

        if point_count == 0:
            logger.warning(
                "No points supplied. Skipping upsert."
            )
            return

        first_point = points[0]

        try:
            collection = self.client.get_collection(collection_name)

            logger.info(
                "Fetched collection metadata for '%s'.",
                collection_name,
            )

            try:
                expected_dimension = collection.config.params.vectors.size

                logger.info(
                    "Collection vector dimension: %s",
                    expected_dimension,
                )

                logger.info(
                    "Embedding vector dimension: %d",
                    len(first_point.vector),
                )

                if expected_dimension != len(first_point.vector):
                    raise ValueError(
                        f"Vector dimension mismatch for collection "
                        f"'{collection_name}': expected {expected_dimension}, "
                        f"received {len(first_point.vector)}"
                    )
            except AttributeError:
                logger.warning(
                    "Unable to inspect collection vector configuration. "
                    "This may be due to a different qdrant-client version."
                )

            logger.info(
                "First point id: %s",
                first_point.id,
            )

            logger.info(
                "First point payload keys: %s",
                sorted(first_point.payload.keys()),
            )

            batches = self._split_upsert_batches(points)
            for batch_index, batch in enumerate(batches, start=1):
                logger.info(
                    "Upserting Qdrant batch %d/%d (%d points).",
                    batch_index,
                    len(batches),
                    len(batch),
                )
                self.client.upsert(
                    collection_name=collection_name,
                    points=batch,
                    wait=True,
                )

            logger.info(
                "Successfully upserted %d points into '%s'.",
                point_count,
                collection_name,
            )

        except UnexpectedResponse as exc:
            logger.exception(
                "Qdrant rejected the upsert request."
            )

            logger.error(
                "HTTP status: %s",
                getattr(exc, "status_code", "unknown"),
            )

            logger.error(
                "Response body: %s",
                getattr(exc, "content", "unavailable"),
            )

            raise

        except Exception:
            logger.exception(
                "Unexpected error during Qdrant upsert."
            )
            raise

    @staticmethod
    def _point_payload_size(point: PointStruct) -> int:
        payload = point.payload or {}
        if hasattr(point, "model_dump"):
            data = point.model_dump(exclude_none=True, mode="json")
        elif hasattr(point, "dict"):
            data = point.dict(exclude_none=True)
        else:
            data = {"id": point.id, "vector": point.vector, "payload": payload}
        return len(json.dumps({"id": point.id, "vector": point.vector, "payload": payload}, separators=(",", ":")).encode("utf-8"))

    @classmethod
    def _split_upsert_batches(cls, points: list[PointStruct], max_payload_bytes: int = 24 * 1024 * 1024) -> list[list[PointStruct]]:
        batches: list[list[PointStruct]] = []
        current: list[PointStruct] = []
        current_size = 0

        for point in points:
            point_size = cls._point_payload_size(point)
            if current and current_size + point_size > max_payload_bytes:
                batches.append(current)
                current = []
                current_size = 0

            current.append(point)
            current_size += point_size

        if current:
            batches.append(current)

        return batches

    def scroll_points(
        self,
        collection_name: str,
        limit: int = 1000,
        offset=None,
    ):
        """Read payloads in bounded pages for lexical candidate generation."""
        return self.client.scroll(
            collection_name=collection_name,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

    def query_points(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[ScoredPoint]:
        logger.info(
            "Querying '%s' (top_k=%d, vector_dimension=%d).",
            collection_name,
            top_k,
            len(query_vector),
        )

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
        )

        logger.info(
            "Query returned %d points.",
            len(response.points),
        )

        return response.points
