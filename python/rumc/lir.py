"""LIR data structures and thin wrappers delegating to rumc._core."""

from __future__ import annotations

from dataclasses import dataclass, replace

from blake3 import blake3

from . import _core
from .frontend import HoleSpec, Type, TypedProgram

RUM_IR_VERSION: int = _core.RUM_IR_VERSION
Shape = tuple[int, ...]


@dataclass(frozen=True)
class Slot:
    name: str
    ty: Type
    shape: Shape


@dataclass(frozen=True)
class Buffer:
    name: str
    shape: Shape
    entries: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Op:
    tag: str
    args: tuple[int, ...]
    shape: Shape
    slot: int = -1
    index: int = -1
    buf: str = ""
    spec: str = ""
    ty: Type | None = None
    branches: tuple[Region, ...] = ()
    columns: tuple[int, ...] = ()
    rows: tuple[tuple[int, ...], ...] = ()
    spine: int = 0
    cycle: int = -1


@dataclass(frozen=True)
class Region:
    params: tuple[Slot, ...]
    plan: tuple[Op, ...]
    result: int


@dataclass(frozen=True)
class Layout:
    version: int
    inputs: tuple[Slot, ...]
    output: Slot
    buffers: tuple[Buffer, ...]
    plan: tuple[Op, ...]
    holes: tuple[HoleSpec, ...]
    hash: str
    nat_output_support: int | None = None


def dim(ty: Type) -> int:
    return _core.dim(ty)


def shape(ty: Type) -> Shape:
    return _core.shape(ty)


def canonical(lay: Layout) -> bytes:
    return _core.canonical(lay)


def verify_lir(layout: Layout) -> None:
    _core.verify_lir(layout)


def show(layout: Layout) -> str:
    return _core.show(layout)


def make_layout(
    program: TypedProgram,
    *,
    max_dense_elems: int = 1 << 24,
    max_nat_support: int = 4096,
    max_plan_ops: int = 1 << 20,
    slack: int = 0,
) -> Layout:
    layout: Layout = _core.make_layout(
        program,
        max_dense_elems=max_dense_elems,
        max_nat_support=max_nat_support,
        max_plan_ops=max_plan_ops,
        slack=slack,
    )
    if RUM_IR_VERSION != _core.RUM_IR_VERSION:
        bumped = replace(layout, version=RUM_IR_VERSION)
        return replace(bumped, hash=blake3(canonical(bumped)).hexdigest())
    return layout
