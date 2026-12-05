from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass
class _Flight(Generic[T]):
    event: threading.Event = field(default_factory=threading.Event)
    value: T | None = None
    error: BaseException | None = None


class PromptResponseCache(Generic[T]):
    """Thread-safe bounded TTL cache with per-key request coalescing.

    Only successful, non-None values are retained. Concurrent callers for the
    same key share a single in-progress generation instead of stampeding the LLM.
    """

    def __init__(self, max_size: int = 256, ttl_seconds: float = 3600) -> None:
        self.max_size = max(0, max_size)
        self.ttl_seconds = max(0, ttl_seconds)
        self._values: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._inflight: dict[str, _Flight[T]] = {}
        self._lock = threading.Lock()

    def _get_locked(self, key: str) -> tuple[bool, T | None]:
        if self.max_size == 0 or self.ttl_seconds == 0:
            return False, None
        entry = self._values.get(key)
        if entry is None:
            return False, None
        created_at, value = entry
        if time.monotonic() - created_at >= self.ttl_seconds:
            del self._values[key]
            return False, None
        self._values.move_to_end(key)
        return True, value

    def _set(self, key: str, value: T) -> None:
        if self.max_size == 0 or self.ttl_seconds == 0:
            return
        with self._lock:
            self._values[key] = (time.monotonic(), value)
            self._values.move_to_end(key)
            while len(self._values) > self.max_size:
                self._values.popitem(last=False)

    def get_or_compute(self, key: str, compute: Callable[[], T]) -> T:
        with self._lock:
            # Check the cache and in-flight map atomically, so a request that
            # missed just before another request completed cannot duplicate work.
            cached, value = self._get_locked(key)
            if cached:
                return value  # type: ignore[return-value]
            flight = self._inflight.get(key)
            is_owner = flight is None
            if flight is None:
                flight = _Flight()
                self._inflight[key] = flight

        if not is_owner:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value  # type: ignore[return-value]

        try:
            result = compute()
            flight.value = result
            if result is not None:
                self._set(key, result)
            return result
        except BaseException as error:
            flight.error = error
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
                flight.event.set()
