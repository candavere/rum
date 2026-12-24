"""Thin forwarding wrappers delegating region lowering to rumc._core."""

from __future__ import annotations

from . import _core
from .frontend import Node, TypedProgram
from .lir import Buffer, Layout


class _Budget:
    def __init__(
        self,
        root: Node,
        max_dense: int,
        max_ops: int,
        shared: frozenset[int],
        max_nat_support: int = 4096,
    ) -> None:
        self.root = root
        self.dense = max_dense
        self.ops = max_ops
        self.shared = shared
        self.max_nat_support = max_nat_support
        self.buffers: list[Buffer] = []


class RegionScope:
    def __init__(self, budget: _Budget) -> None:
        self.budget = budget


def lower(
    program: TypedProgram, max_dense: int, max_ops: int, max_nat_support: int = 4096
) -> Layout:
    return _core.lower_raw(
        program,
        max_dense=max_dense,
        max_ops=max_ops,
        max_nat_support=max_nat_support,
    )
