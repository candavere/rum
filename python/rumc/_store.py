"""Weakly hold immutable compiled constants between module constructions."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock
from weakref import WeakValueDictionary

from torch import Tensor, device, dtype

BufferKey = tuple[str, str, device, dtype]


class BufferStore:
    def __init__(self) -> None:
        self._cache: WeakValueDictionary[BufferKey, Tensor] = WeakValueDictionary()
        self._lock = RLock()

    def acquire(self, key: BufferKey, build: Callable[[], Tensor]) -> Tensor:
        with self._lock:
            value = self._cache.get(key)
            if value is None:
                value = build()
                if (
                    value.requires_grad
                    or value.device != key[2]
                    or value.dtype != key[3]
                ):
                    raise ValueError(f"invalid constant for {key[1]}")
                self._cache[key] = value
            return value


DEFAULT_STORE = BufferStore()
