"""Thin forwarding wrappers delegating iteration analysis to rumc._core."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from . import _core
from .frontend import HoleSpec, Node
from .lir import Layout, Op

if TYPE_CHECKING:
    from ._regions import RegionScope


def with_powers(op: Op, n: Node, scope: RegionScope) -> Op:
    del scope
    # Preserve conservative bailout for synthetic opaque nodes outside surface syntax.
    todo = [n]
    seen: set[int] = set()
    allowed = set(_core.tir_kinds()) - {"Extern"}
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.kind not in allowed:
            return op
        todo.extend(node.children)
    return op


def finish(raw: Layout, limit: int, dense: int, max_ops: int) -> Layout:
    holes = cast(tuple[object, ...], raw.holes)
    if holes and not all(isinstance(h, HoleSpec) for h in holes):
        return raw
    return _core.finish_layout(raw, limit=limit, dense=dense, max_ops=max_ops)
