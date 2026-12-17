"""Weakly hold immutable compiled constants between module constructions."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from threading import RLock
from weakref import WeakKeyDictionary, WeakValueDictionary

from torch import Tensor, device, dtype

BufferKey = tuple[str, str, device, dtype]


class BufferStore:
    def __init__(self) -> None:
        self._cache: WeakValueDictionary[BufferKey, Tensor] = WeakValueDictionary()
        self._lock = RLock()
        self._pending: dict[object, set[BufferKey]] = {}
        self._holders: WeakKeyDictionary[object, frozenset[BufferKey]] = WeakKeyDictionary()

    def __deepcopy__(self, memo: dict[int, object]) -> BufferStore:
        # A module copy does not duplicate the cache or its ownership records.
        return self

    def bind(self, owner: object, keys: frozenset[BufferKey]) -> None:
        with self._lock:
            if keys:
                self._holders[owner] = keys
            else:
                self._holders.pop(owner, None)

    def replace_binding(self, owner: object, keys: frozenset[BufferKey]) -> None:
        with self._lock:
            previous = self._holders.get(owner)
            try:
                self.bind(owner, keys)
            except BaseException:
                if previous is None:
                    self._holders.pop(owner, None)
                else:
                    self._holders[owner] = previous
                raise

    @contextmanager
    def reserve(self) -> Generator[tuple[Callable[[BufferKey], None], Callable[[object], None]]]:
        """Track uncommitted acquisitions until the switch completes."""
        token = object()
        with self._lock:
            self._pending[token] = set()

        def record(key: BufferKey) -> None:
            with self._lock:
                self._pending[token].add(key)

        def publish(owner: object) -> None:
            with self._lock:
                self.replace_binding(owner, frozenset(self._pending[token]))
                self._pending.pop(token)

        try:
            yield record, publish
        finally:
            with self._lock:
                for key in self._pending.pop(token, ()):
                    if not self.refcount(key):
                        self._cache.pop(key, None)

    def refcount(self, key: BufferKey) -> int:
        """Count committed holders and pending acquisitions."""
        with self._lock:
            return sum(key in keys for keys in list(self._holders.values())) + sum(
                key in keys for keys in self._pending.values()
            )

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
