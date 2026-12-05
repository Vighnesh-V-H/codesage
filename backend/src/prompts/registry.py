from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptDefinition:
    """Immutable prompt text with an explicit, cache-relevant version."""

    name: str
    version: str
    template: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.template.encode("utf-8")).hexdigest()

    def render(self, **variables: Any) -> str:
        """Render a prompt while keeping its source and version explicit."""
        return self.template.format_map(variables)

    def cache_key(
        self,
        *,
        model: str,
        input_text: str,
        generation_parameters: dict[str, Any] | None = None,
    ) -> str:
        """Build a stable key that naturally invalidates on prompt/model changes."""
        identity = {
            "prompt_name": self.name,
            "prompt_version": self.version,
            "prompt_content_hash": self.content_hash,
            "model": model,
            "input": input_text,
            "generation_parameters": generation_parameters or {},
        }
        serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


HYDE_QUERY_PROMPT = PromptDefinition(
    name="hyde_repository_query",
    version="1",
    # Keep the stable system prefix separate from the user query. Providers with
    # automatic prefix caching can reuse this portion across distinct queries.
    template=(
        "Write a concise hypothetical code-repository passage that would "
        "directly answer the user's question. Include plausible technical "
        "terms, identifiers, and implementation details useful for semantic "
        "retrieval. Do not answer the question, invent file paths, or use "
        "markdown fences. Return only the passage."
    ),
)
