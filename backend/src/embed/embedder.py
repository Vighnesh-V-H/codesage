from __future__ import annotations

from typing import Literal

from openai import OpenAI

from src.chunking.limits import MAX_CHUNK_TOKENS, token_count
from src.chunking.models import Chunk
from src.core.config import config

BATCH_TOKEN_BUDGET = 7500
BATCH_ITEM_LIMIT = 64


class EmbeddingService:
    def __init__(self, client: OpenAI) -> None:
        self.client = client

    def get_embeddings(
        self,
        chunks: str | Chunk | list[str | Chunk],
        input_type: Literal["query", "passage"] = "passage",
        model: str | None = None,
        dimensions: int = 1536,
    ) -> list[float] | list[list[float]]:
        is_single = isinstance(chunks, (str, Chunk))
        chunk_list = [chunks] if is_single else chunks
        resolved_model = model or config.EMBEDDING_MODEL

        texts = [self._embedding_text(c) if isinstance(c, Chunk) else c for c in chunk_list]
        texts = self._normalize_texts(texts)

        embeddings = self._request_embeddings_batched(
            texts=texts,
            input_type=input_type,
            model=resolved_model,
            dimensions=dimensions,
        )
        return embeddings[0] if is_single else embeddings

    @staticmethod
    def _embedding_text(chunk: Chunk) -> str:
        metadata = chunk.metadata
        context = [
            f"File: {metadata['file_path']}" if metadata.get("file_path") else None,
            f"Language: {metadata['language']}" if metadata.get("language") else None,
            f"Symbol: {metadata['symbol']}" if metadata.get("symbol") else None,
            f"Enclosing symbol: {metadata['parent']}" if metadata.get("parent") else None,
        ]
        prefix = "\n".join(value for value in context if value)
        contextual_text = f"{prefix}\n\nCode:\n{chunk.text}" if prefix else chunk.text
        # Keep structural context where possible without ever exceeding the model's
        # embedding limit, even for unusually long file paths or symbol names.
        return contextual_text if token_count(contextual_text) <= MAX_CHUNK_TOKENS else chunk.text

    def _normalize_texts(self, texts: list[str]) -> list[str]:
        normalized: list[str] = []
        for index, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(f"Embedding input at index {index} is empty")
            if token_count(text) > MAX_CHUNK_TOKENS:
                raise ValueError(
                    f"Embedding input at index {index} exceeds "
                    f"the {MAX_CHUNK_TOKENS}-token limit; split it before embedding"
                )
            normalized.append(text)
        return normalized

    def _request_embeddings_batched(
        self,
        texts: list[str],
        input_type: Literal["query", "passage"],
        model: str,
        dimensions: int,
    ) -> list[list[float]]:
        all_embeddings: list[list[float]] = []

        for batch in self._make_batches(texts):
            all_embeddings.extend(
                self._request_embeddings(
                    texts=batch,
                    input_type=input_type,
                    model=model,
                    dimensions=dimensions,
                )
            )

        return all_embeddings

    def _make_batches(self, texts: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0

        for text in texts:
            t = token_count(text)

            exceeds_token_budget = current and (
                current_tokens + t > BATCH_TOKEN_BUDGET)
            exceeds_item_limit = len(current) >= BATCH_ITEM_LIMIT

            if exceeds_token_budget or exceeds_item_limit:
                batches.append(current)
                current = []
                current_tokens = 0

            current.append(text)
            current_tokens += t

        if current:
            batches.append(current)

        return batches

    def _request_embeddings(
        self,
        texts: list[str],
        input_type: Literal["query", "passage"],
        model: str,
        dimensions: int,
    ) -> list[list[float]]:
        response = self.client.embeddings.create(
            input=texts,
            model=model,
            dimensions=dimensions,
            encoding_format="float",
            extra_body={
                "input_type": input_type,
                "truncate": "END",
            },
        )
        return [item.embedding for item in response.data]
