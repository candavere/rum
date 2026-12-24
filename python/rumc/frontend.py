"""Front-end data types and thin wrappers delegating to rumc._core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from . import _core
from .errors import RumError


@dataclass(frozen=True, slots=True)
class Span:
    """Offsets are UTF-8 bytes; end is exclusive."""

    filename: str
    start: int
    end: int


class Diagnostic(RumError):
    """Source problem, with a primary range and optional related ranges."""


class IrViolation(RumError):
    def __init__(self, node: Node, message: str):
        super().__init__(
            "IE0001",
            f"node {node.id}: {message}",
            node.span,
            "Check compiler annotations and binder resolution.",
        )


@dataclass(frozen=True, slots=True, eq=False)
class Type:
    kind: str
    arg: Type | None = None
    result: Type | None = None
    size: int | None = None
    _hash: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind == "Vec":
            if (
                type(self.size) is not int
                or not 0 <= self.size < 2**32
                or self.arg is not None
                or self.result is not None
            ):
                raise ValueError("Vec needs a u32 dimension")
        elif self.size is not None:
            raise ValueError("Only Vec takes a size")
        elif self.kind == "Fun":
            if not isinstance(self.arg, Type) or not isinstance(self.result, Type):
                raise ValueError("Fun needs a domain and a codomain")
        elif (
            self.kind not in ("Bool", "Nat")
            or self.arg is not None
            or self.result is not None
        ):
            raise ValueError("expected Bool, Nat, Vec or Fun")
        object.__setattr__(
            self, "_hash", hash((self.kind, self.arg, self.result, self.size))
        )

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Type):
            return NotImplemented
        work: list[tuple[Type, Type]] = [(self, other)]
        while work:
            left, right = work.pop()
            if left is right:
                continue
            if (
                left.kind != right.kind
                or left.size != right.size
                or hash(left) != hash(right)
            ):
                return False
            if left.arg and left.result and right.arg and right.result:
                work.extend(((left.arg, right.arg), (left.result, right.result)))
        return True

    def __str__(self) -> str:
        out: list[str] = []
        work: list[Type | str] = [self]
        while work:
            item = work.pop()
            if isinstance(item, str):
                out.append(item)
            elif item.arg and item.result:
                work.extend((item.result, " -> "))
                if item.arg.kind == "Fun":
                    work.extend((")", item.arg, "("))
                else:
                    work.append(item.arg)
            else:
                out.append(item.kind if item.size is None else f"Vec[{item.size}]")
        return "".join(out)


BOOL = Type("Bool")
NAT = Type("Nat")


@dataclass(frozen=True, slots=True, eq=False)
class Expr:
    kind: str
    span: Span = field(compare=False)
    name: str | None = None
    param: Type | None = None
    children: tuple[Expr, ...] = ()
    name_span: Span | None = field(default=None, compare=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expr):
            return NotImplemented
        work: list[tuple[Expr, Expr]] = [(self, other)]
        while work:
            a, b = work.pop()
            if a is b:
                continue
            if (a.kind, a.name, a.param, len(a.children)) != (
                b.kind,
                b.name,
                b.param,
                len(b.children),
            ):
                return False
            work.extend(zip(a.children, b.children, strict=True))
        return True


class HoleSpec(NamedTuple):
    name: str
    in_type: Type
    out_type: Type


@dataclass(frozen=True, slots=True)
class ExternDecl:
    name: str
    ty: Type
    span: Span = field(compare=False)


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    ty: Type
    root: Expr
    source: str = field(compare=False)
    filename: str = field(compare=False)
    span: Span = field(compare=False)
    type_span: Span = field(compare=False)
    externs: tuple[ExternDecl, ...] = ()


@dataclass(frozen=True, slots=True)
class Node:
    id: int
    kind: str
    ty: Type
    ctx: tuple[int, ...]
    span: Span
    binder: int | None = None
    name: str | None = None
    children: tuple[Node, ...] = ()


@dataclass(frozen=True, slots=True)
class TypedProgram:
    name: str
    ty: Type
    root: Node
    source: str
    filename: str
    types: tuple[Type, ...]
    contexts: tuple[tuple[int, ...], ...]
    shared: frozenset[int] = frozenset()
    externs: tuple[HoleSpec, ...] = ()


def valid_hole(spec: object) -> bool:
    return (
        isinstance(spec, HoleSpec)
        and type(spec.name) is str
        and _core.is_identifier(spec.name)
        and type(spec.in_type) is Type
        and type(spec.out_type) is Type
    )


def parse(source: str, *, filename: str = "<input>") -> Program:
    return _core.parse(source, filename)


def pretty(program: Program | TypedProgram) -> str:
    return _core.pretty_program(program)


def check(program: Program | str) -> TypedProgram:
    return _core.check(program)


def verify_tir(p: TypedProgram) -> None:
    _core.verify_tir(p)


def verify_tir_fragment(
    p: TypedProgram,
    root: Node,
    ty: Type,
    ctx: tuple[int, ...],
    bindings: dict[int, tuple[str, Type]],
) -> None:
    _core.verify_tir_fragment(p, root, ty, ctx, bindings)
