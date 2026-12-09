from __future__ import annotations

import copy
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from rank_bm25 import BM25Okapi

from src.chunking.models import Chunk
from src.core.config import config
from src.embed.embedder import EmbeddingService
from src.qdrant.qdrant import QdrantService
from src.qdrant.text_search import tokenize

logger = logging.getLogger(__name__)

_RERANK_CANDIDATE_LIMIT = 50
_LEXICAL_CACHE_TTL_SECONDS = 60
_SCROLL_PAGE_SIZE = 1000
_MAX_LEXICAL_DOCUMENTS = 50_000
_RRF_K = 60


def _tokens(text: str) -> list[str]:
    """Tokenize prose and common code identifiers for the BM25 fallback."""
    return tokenize(text)


class VectorStore:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        qdrant_service: QdrantService,
        reranker: Any | None = None,
        hyde_transformer: Any | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service
        self._reranker = reranker
        self._hyde_transformer = hyde_transformer
        self._lexical_corpus: dict[str, tuple[float, list[Any], list[list[str]], BM25Okapi | None]] = {}
        self._result_cache: OrderedDict[tuple[str, str, int, str], tuple[float, dict[str, list[Any]]]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._retrieval_executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="rag-retrieval")

    def _get_reranker(self):
        if self._reranker is None:
            # Avoid importing/loading the model on API startup or for cache hits.
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(config.RERANKER_MODEL)
        return self._reranker

    def _get_hyde_transformer(self):
        if self._hyde_transformer is None:
            client = getattr(self.embedding_service, "client", None)
            if client is None:
                return None
            from src.services.hyde import HyDEQueryTransformer

            self._hyde_transformer = HyDEQueryTransformer(client=client)
        return self._hyde_transformer

    @staticmethod
    def _copy_results(results: dict[str, list[Any]]) -> dict[str, list[Any]]:
        return copy.deepcopy(results)

    def _cached_results(self, key: tuple[str, str, int, str]) -> dict[str, list[Any]] | None:
        ttl = max(0, config.RAG_RESULT_CACHE_TTL_SECONDS)
        if ttl == 0:
            return None
        now = time.monotonic()
        lexical_snapshot = self._lexical_corpus.get(key[0])
        if (
            lexical_snapshot is not None
            and now - lexical_snapshot[0] >= _LEXICAL_CACHE_TTL_SECONDS
        ):
            with self._cache_lock:
                for cached_key in [item for item in self._result_cache if item[0] == key[0]]:
                    self._result_cache.pop(cached_key, None)
            return None

        with self._cache_lock:
            cached = self._result_cache.get(key)
            if cached is None:
                return None
            created_at, results = cached
            if now - created_at >= ttl:
                del self._result_cache[key]
                return None
            self._result_cache.move_to_end(key)
            return self._copy_results(results)

    def _cache_results(self, key: tuple[str, str, int, str], results: dict[str, list[Any]]) -> None:
        max_size = max(0, config.RAG_RESULT_CACHE_SIZE)
        if max_size == 0 or config.RAG_RESULT_CACHE_TTL_SECONDS <= 0:
            return
        with self._cache_lock:
            self._result_cache[key] = (time.monotonic(), self._copy_results(results))
            self._result_cache.move_to_end(key)
            while len(self._result_cache) > max_size:
                self._result_cache.popitem(last=False)

    def _invalidate_collection_caches(self, collection_name: str) -> None:
        self._lexical_corpus.pop(collection_name, None)
        with self._cache_lock:
            for key in [key for key in self._result_cache if key[0] == collection_name]:
                self._result_cache.pop(key, None)

    def store_embeddings(
        self,
        collection_name: str,
        chunks: Iterable[Chunk],
        model: str | None = None,
        batch_size: int | None = None,
    ) -> int:
        """Embed and upsert chunks in bounded batches to limit worker memory use."""
        self._invalidate_collection_caches(collection_name)
        resolved_batch_size = max(1, batch_size or config.RAG_CHUNK_BATCH_SIZE)
        staging_collection = (
            f"{collection_name}__staging_{uuid.uuid4().hex[:12]}"
        )
        iterator = iter(chunks)
        stored_count = 0
        collection_ready = False
        indexing_complete = False
        published = False

        try:
            while True:
                chunk_batch: list[Chunk] = []
                try:
                    for _ in range(resolved_batch_size):
                        chunk_batch.append(next(iterator))
                except StopIteration:
                    pass

                if not chunk_batch:
                    break

                embeddings = self.embedding_service.get_embeddings(
                    chunk_batch,
                    model=model,
                    input_type="passage",
                )
                if len(embeddings) != len(chunk_batch):
                    raise ValueError(
                        f"Embedding count ({len(embeddings)}) does not match "
                        f"chunk count ({len(chunk_batch)}); refusing to misalign stored data"
                    )

                if not collection_ready:
                    self.qdrant_service.create_collection(
                        collection_name=staging_collection,
                        vector_size=len(embeddings[0]),
                    )
                    collection_ready = True

                points = self.qdrant_service.build_points(
                    chunks=chunk_batch,
                    embeddings=embeddings,
                )
                if len(points) != len(chunk_batch):
                    raise ValueError("Qdrant point count does not match the chunk batch")
                self.qdrant_service.upsert_points(
                    collection_name=staging_collection,
                    points=points,
                )
                stored_count += len(chunk_batch)
                logger.info(
                    "Indexed batch of %d chunks in '%s' (%d total).",
                    len(chunk_batch),
                    staging_collection,
                    stored_count,
                )

            indexing_complete = True
            if stored_count:
                self.qdrant_service.publish_collection(
                    collection_name=collection_name,
                    staging_collection=staging_collection,
                )
                published = True
        finally:
            if collection_ready and not published:
                if indexing_complete:
                    # Publishing may have failed after the alias swap. Keep the
                    # complete staging data instead of deleting live vectors.
                    logger.warning(
                        "Publishing '%s' failed; retaining staging collection '%s'.",
                        collection_name,
                        staging_collection,
                    )
                else:
                    try:
                        self.qdrant_service.delete_collection(staging_collection)
                    except Exception:
                        logger.warning(
                            "Could not discard failed staging collection '%s'.",
                            staging_collection,
                            exc_info=True,
                        )
            self._invalidate_collection_caches(collection_name)

        logger.info("Indexed %d chunks in collection '%s'.", stored_count, collection_name)
        return stored_count

    def _get_query_embedding(self, query: str, model: str | None) -> list[float]:
        if not config.HYDE_ENABLED:
            return self.embedding_service.get_embeddings(
                query,
                model=model,
                input_type="query",
            )

        transformer = self._get_hyde_transformer()
        hypothetical = transformer.transform(query) if transformer is not None else None
        if not hypothetical:
            return self.embedding_service.get_embeddings(
                query,
                model=model,
                input_type="query",
            )

        try:
            embeddings = self.embedding_service.get_embeddings(
                [query, hypothetical],
                model=model,
                input_type="query",
            )
            if len(embeddings) != 2 or len(embeddings[0]) != len(embeddings[1]):
                raise ValueError("HyDE embedding response was not query-aligned")
            # Average the original and hypothetical vectors to retain user intent
            # while adding the terminology from the generated passage.
            return [
                (float(original) + float(hypothetical_value)) / 2
                for original, hypothetical_value in zip(embeddings[0], embeddings[1])
            ]
        except Exception:
            logger.warning("Embedding the HyDE passage failed; using the original query.", exc_info=True)
            return self.embedding_service.get_embeddings(
                query,
                model=model,
                input_type="query",
            )

    def _bm25_candidates(self, query: str, collection_name: str, candidate_limit: int) -> list[Any]:
        cached = self._lexical_corpus.get(collection_name)
        if cached is None or time.monotonic() - cached[0] >= _LEXICAL_CACHE_TTL_SECONDS:
            lexical_points = []
            offset = None
            while len(lexical_points) < _MAX_LEXICAL_DOCUMENTS:
                page, offset = self.qdrant_service.scroll_points(
                    collection_name,
                    limit=min(_SCROLL_PAGE_SIZE, _MAX_LEXICAL_DOCUMENTS - len(lexical_points)),
                    offset=offset,
                )
                lexical_points.extend(
                    point for point in page if (point.payload or {}).get("text")
                )
                if offset is None or not page:
                    break
            tokenized_documents = [
                _tokens(str((point.payload or {}).get("text", "")))
                for point in lexical_points
            ]
            bm25 = BM25Okapi(tokenized_documents) if tokenized_documents else None
            cached = (time.monotonic(), lexical_points, tokenized_documents, bm25)
            self._lexical_corpus[collection_name] = cached

        _, lexical_points, tokenized_documents, bm25 = cached
        query_tokens = _tokens(query)
        if bm25 is None or not query_tokens:
            return []

        lexical_scores = bm25.get_scores(query_tokens)
        query_terms = set(query_tokens)
        ranked = sorted(
            (
                (point, float(score))
                for index, (point, score) in enumerate(zip(lexical_points, lexical_scores))
                if query_terms.intersection(tokenized_documents[index])
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:candidate_limit]
        return [point for point, _ in ranked]

    def _lexical_candidates(
        self,
        query: str,
        query_embedding: list[float],
        collection_name: str,
        candidate_limit: int,
    ) -> list[Any]:
        indexed_search = getattr(self.qdrant_service, "search_text_points", None)
        if indexed_search is not None:
            lexical_results = indexed_search(
                collection_name=collection_name,
                query=query,
                query_vector=query_embedding,
                top_k=candidate_limit,
            )
            if lexical_results is not None:
                return lexical_results
        # Backwards-compatible fallback for adapters without Qdrant full-text search.
        return self._bm25_candidates(query, collection_name, candidate_limit)

    def _resolve_collection_name(self, collection_name: str) -> str:
        """Resolve a logical repository name to its live collection or alias."""
        resolver = getattr(self.qdrant_service, "resolve_collection_name", None)
        if resolver is None:
            return collection_name
        return resolver(collection_name) or collection_name

    def retrieve_results(
        self,
        query: str,
        collection_name: str,
        top_k: int = 5,
        model: str | None = None,
    ) -> dict[str, list[Any]]:
        """Run cached hybrid retrieval, indexed lexical candidate search, and reranking."""
        normalized_query = query.strip()
        cache_key = (collection_name, normalized_query, top_k, model or config.EMBEDDING_MODEL)
        cached_results = self._cached_results(cache_key)
        if cached_results is not None:
            logger.debug("Returning cached retrieval results for '%s'.", collection_name)
            return cached_results

        resolved_collection_name = self._resolve_collection_name(collection_name)
        logger.info(
            "Starting retrieval from collection '%s' (resolved as '%s').",
            collection_name,
            resolved_collection_name,
        )
        query_embedding = self._get_query_embedding(normalized_query, model)
        rerank_limit = max(1, config.RAG_RERANK_CANDIDATE_LIMIT or _RERANK_CANDIDATE_LIMIT)
        candidate_limit = min(max(top_k * 10, rerank_limit), 200)

        # Run independent Qdrant retrieval paths concurrently to bound latency by
        # the slower path rather than the sum of dense and lexical request times.
        dense_future = self._retrieval_executor.submit(
            self.qdrant_service.query_points,
            collection_name=resolved_collection_name,
            query_vector=query_embedding,
            top_k=candidate_limit,
        )
        lexical_future = self._retrieval_executor.submit(
            self._lexical_candidates,
            normalized_query,
            query_embedding,
            resolved_collection_name,
            candidate_limit,
        )
        dense_results = dense_future.result()
        lexical_results = lexical_future.result()

        fused: dict[Any, tuple[Any, float]] = {}
        for rank, point in enumerate(dense_results, start=1):
            fused[point.id] = (point, 1.0 / (_RRF_K + rank))
        for rank, point in enumerate(lexical_results, start=1):
            existing = fused.get(point.id)
            if existing is None:
                fused[point.id] = (point, 1.0 / (_RRF_K + rank))
            else:
                # Keep the dense scored point and add the independent lexical rank.
                fused[point.id] = (existing[0], existing[1] + 1.0 / (_RRF_K + rank))

        candidates = sorted(fused.values(), key=lambda item: item[1], reverse=True)
        candidates = candidates[: min(candidate_limit, max(top_k, rerank_limit))]
        rerank_inputs = [
            [normalized_query, str((point.payload or {}).get("text", ""))]
            for point, _ in candidates
        ]

        reranked: list[tuple[tuple[Any, float], float]]
        if rerank_inputs:
            try:
                rerank_scores = self._get_reranker().predict(rerank_inputs)
                if len(rerank_scores) != len(candidates):
                    raise ValueError("Reranker returned a score count that does not match candidates")
                reranked = sorted(
                    zip(candidates, (float(score) for score in rerank_scores)),
                    key=lambda item: item[1],
                    reverse=True,
                )[:top_k]
            except Exception:
                logger.warning("Reranking failed; returning RRF-ranked results.", exc_info=True)
                reranked = [
                    (candidate, candidate[1])
                    for candidate in candidates[:top_k]
                ]
        else:
            reranked = []

        results = [item[0][0] for item in reranked]
        final_scores = {point.id: score for (point, _), score in reranked}
        retrieved_ids: list[Any] = []
        retrieved_texts: list[str] = []
        retrieved_metadata: list[dict[str, Any]] = []
        similarity_scores: list[float] = []

        for result in results:
            payload = result.payload or {}
            retrieved_ids.append(result.id)
            retrieved_texts.append(str(payload.get("text", "")))
            retrieved_metadata.append({key: value for key, value in payload.items() if key != "text"})
            similarity_scores.append(final_scores[result.id])

        response = {
            "retrieved_ids": retrieved_ids,
            "retrieved_texts": retrieved_texts,
            "retrieved_metadata": retrieved_metadata,
            "similarity_scores": similarity_scores,
        }
        self._cache_results(cache_key, response)
        logger.info(
            "Hybrid retrieval fused %d candidates and returned %d reranked results.",
            len(fused),
            len(results),
        )
        return response
