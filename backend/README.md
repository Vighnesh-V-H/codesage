# CodeSage backend

## Versioned prompt caching

LLM prompts live in `src/prompts/registry.py` as immutable `PromptDefinition`s.
Give each prompt a stable name and explicit version; bump the version whenever its intended behavior changes. The prompt content hash is also part of the cache key, so an edit invalidates old entries even if the version was accidentally left unchanged.

`HyDEQueryTransformer` caches successful generated passages using the prompt name/version/content, model, normalized query, and generation parameters. Its bounded TTL/LRU cache is process-local and coalesces concurrent requests for the same key. Configure it with:

- `PROMPT_CACHE_TTL_SECONDS` (default `3600`; `0` disables retained entries)
- `PROMPT_CACHE_SIZE` (default `256`; `0` disables retained entries)

The static system prompt is sent before the per-request user message to preserve a reusable prompt prefix for providers that offer automatic prompt-prefix caching. Provider-side caching is opportunistic; the backend does not rely on provider-specific cache parameters.
