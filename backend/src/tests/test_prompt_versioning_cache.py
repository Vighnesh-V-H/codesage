from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

from src.prompts.cache import PromptResponseCache
from src.prompts.registry import HYDE_QUERY_PROMPT, PromptDefinition
from src.services.hyde import HyDEQueryTransformer


class FakeCompletionClient:
    def __init__(self, response="hypothetical passage"):
        self.response = response
        self.calls = []
        self._lock = Lock()

    @property
    def chat(self):
        return SimpleNamespace(completions=self)

    def create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.response))]
        )


def test_hyde_cache_reuses_same_versioned_prompt_request():
    client = FakeCompletionClient()
    transformer = HyDEQueryTransformer(client=client)

    assert transformer.transform("  find auth flow  ") == "hypothetical passage"
    assert transformer.transform("find auth flow") == "hypothetical passage"

    assert len(client.calls) == 1
    assert client.calls[0]["messages"][0]["content"] == HYDE_QUERY_PROMPT.template
    assert client.calls[0]["messages"][1]["content"] == "find auth flow"


def test_prompt_version_and_model_are_part_of_the_cache_identity():
    client = FakeCompletionClient()
    first_prompt = PromptDefinition("hyde", "1", "stable system prompt")
    revised_prompt = PromptDefinition("hyde", "2", "stable system prompt")
    transformer = HyDEQueryTransformer(
        client=client,
        model="model-a",
        prompt=first_prompt,
    )

    transformer.transform("query")
    transformer.prompt = revised_prompt
    transformer.transform("query")
    transformer.model = "model-b"
    transformer.transform("query")

    assert len(client.calls) == 3


def test_prompt_content_hash_invalidates_even_if_version_was_not_bumped():
    first = PromptDefinition("hyde", "1", "original")
    changed = PromptDefinition("hyde", "1", "edited")

    assert first.cache_key(model="model", input_text="query") != changed.cache_key(
        model="model", input_text="query"
    )


def test_empty_queries_do_not_call_the_model():
    client = FakeCompletionClient()
    transformer = HyDEQueryTransformer(client=client)

    assert transformer.transform(" \n ") is None
    assert client.calls == []


def test_prompt_cache_coalesces_concurrent_requests():
    cache = PromptResponseCache[str](max_size=8, ttl_seconds=60)
    entered_compute = Event()
    release_compute = Event()
    calls = 0
    calls_lock = Lock()

    def compute():
        nonlocal calls
        with calls_lock:
            calls += 1
        entered_compute.set()
        assert release_compute.wait(timeout=2)
        return "generated"

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(cache.get_or_compute, "key", compute)]
        assert entered_compute.wait(timeout=2)
        futures.extend(
            executor.submit(cache.get_or_compute, "key", compute)
            for _ in range(3)
        )
        release_compute.set()
        assert [future.result(timeout=2) for future in futures] == ["generated"] * 4

    assert calls == 1
    assert cache.get_or_compute("key", lambda: "unexpected") == "generated"
