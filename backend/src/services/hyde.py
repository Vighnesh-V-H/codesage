from __future__ import annotations

import logging
from typing import Any

from src.core.config import config
from src.prompts.cache import PromptResponseCache
from src.prompts.registry import HYDE_QUERY_PROMPT, PromptDefinition

logger = logging.getLogger(__name__)


class HyDEQueryTransformer:
    """Generate hypothetical passages using a versioned prompt and response cache."""

    def __init__(
        self,
        client: Any,
        model: str | None = None,
        timeout_seconds: float | None = None,
        cache_size: int | None = None,
        cache_ttl_seconds: int | None = None,
        prompt: PromptDefinition = HYDE_QUERY_PROMPT,
    ) -> None:
        self.client = client
        self.model = model or config.HYDE_MODEL or config.AGENTIC_MODEL
        self.timeout_seconds = (
            config.HYDE_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        self.prompt = prompt
        self._cache: PromptResponseCache[str | None] = PromptResponseCache(
            max_size=(
                config.PROMPT_CACHE_SIZE if cache_size is None else cache_size
            ),
            ttl_seconds=(
                config.PROMPT_CACHE_TTL_SECONDS
                if cache_ttl_seconds is None
                else cache_ttl_seconds
            ),
        )

    def transform(self, query: str) -> str | None:
        normalized_query = query.strip()
        if not normalized_query:
            return None

        generation_parameters = {"temperature": 0, "max_tokens": 160}
        cache_key = self.prompt.cache_key(
            model=self.model,
            input_text=normalized_query,
            generation_parameters=generation_parameters,
        )
        return self._cache.get_or_compute(
            cache_key,
            lambda: self._generate(normalized_query, generation_parameters),
        )

    def _generate(
        self,
        query: str,
        generation_parameters: dict[str, Any],
    ) -> str | None:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                # Keep the invariant system prefix first and put per-request data
                # in a separate user message to enable provider-side prefix caching.
                messages=[
                    {"role": "system", "content": self.prompt.render()},
                    {"role": "user", "content": query},
                ],
                **generation_parameters,
                timeout=self.timeout_seconds,
            )
            message = response.choices[0].message.content
            hypothetical = message.strip() if isinstance(message, str) else ""
        except Exception:
            logger.warning("HyDE generation failed; using the original query.", exc_info=True)
            return None

        return hypothetical or None
