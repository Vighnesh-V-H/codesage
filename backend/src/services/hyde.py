from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any

from src.core.config import config

logger = logging.getLogger(__name__)


class HyDEQueryTransformer:
    """Create and cache concise hypothetical code passages for HyDE retrieval."""

    def __init__(
        self,
        client: Any,
        model: str | None = None,
        timeout_seconds: float | None = None,
        cache_size: int = 256,
        cache_ttl_seconds: int = 3600,
    ) -> None:
        self.client = client
        self.model = model or config.HYDE_MODEL or config.AGENTIC_MODEL
        self.timeout_seconds = timeout_seconds or config.HYDE_TIMEOUT_SECONDS
        self.cache_size = max(1, cache_size)
        self.cache_ttl_seconds = max(1, cache_ttl_seconds)
        self._cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def transform(self, query: str) -> str | None:
        normalized_query = query.strip()
        if not normalized_query:
            return None

        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(normalized_query)
            if cached is not None:
                created_at, hypothetical = cached
                if now - created_at < self.cache_ttl_seconds:
                    self._cache.move_to_end(normalized_query)
                    return hypothetical
                del self._cache[normalized_query]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Write a concise hypothetical code-repository passage that would "
                            "directly answer the user's question. Include plausible technical "
                            "terms, identifiers, and implementation details useful for semantic "
                            "retrieval. Do not answer the question, invent file paths, or use "
                            "markdown fences. Return only the passage."
                        ),
                    },
                    {"role": "user", "content": normalized_query},
                ],
                temperature=0,
                max_tokens=160,
                timeout=self.timeout_seconds,
            )
            message = response.choices[0].message.content
            hypothetical = message.strip() if isinstance(message, str) else ""
        except Exception:
            logger.warning("HyDE generation failed; using the original query.", exc_info=True)
            return None

        if not hypothetical:
            return None

        with self._lock:
            self._cache[normalized_query] = (time.monotonic(), hypothetical)
            self._cache.move_to_end(normalized_query)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

        return hypothetical
