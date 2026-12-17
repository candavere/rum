"""Deterministic evaluation of typed source before normalization, independent of torch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .errors import RumEvalError
from .frontend import BOOL, NAT, IrViolation, Node, Type, TypedProgram, verify_tir


@dataclass(frozen=True, slots=True)
class VTrue:
    pass


@dataclass(frozen=True, slots=True)
class VFalse:
    pass


@dataclass(frozen=True, slots=True)
class VNat:
    n: int

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n < 0:
            raise RumEvalError("VNat expects a nonnegative integer")


@dataclass(frozen=True, slots=True)
class VVec:
    data: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class VClosure:
    fn: Node
    captured: tuple[tuple[int, Value], ...]

    def __call__(self, value: Value) -> Value:
        return _run(*_enter(self, value))


Value = VTrue | VFalse | VNat | VVec | VClosure


def _type(value: object) -> Type:
    if isinstance(value, (VTrue, VFalse)):
        return BOOL
    if isinstance(value, VNat):
        return NAT
    if isinstance(value, VVec):
        return Type("Vec", size=len(value.data))
    if isinstance(value, VClosure):
        return value.fn.ty
    raise TypeError(
        "use VTrue(), VFalse(), VNat(n), VVec(data) or a function returned by evaluate"
    )


def _enter(fn: Value, value: Value) -> tuple[Node, dict[int, Value]]:
    if not isinstance(fn, VClosure):
        raise TypeError("cannot apply a non-function value")
    if _type(value) != fn.fn.ty.arg:
        raise TypeError(f"expected {fn.fn.ty.arg}, found {_type(value)}")
    if fn.fn.binder is None:
        raise RumEvalError("function is missing a binder")
    env = dict(fn.captured)
    env[fn.fn.binder] = value
    return fn.fn.children[0], env


def _run(root: Node, bindings: dict[int, Value]) -> Value:
    # Iteration's continuation holds the remaining count, not an unrolled
    # stack of applications. No Python recursion or artificial Nat cutoff.
    work: list[tuple[Node, dict[int, Value], str, int]] = [(root, bindings, "visit", 0)]
    values: list[Value] = []
    while work:
        node, env, action, remaining = work.pop()
        if action == "apply":
            arg, fn = values.pop(), values.pop()
            body, scope = _enter(fn, arg)
            work.append((body, scope, "visit", 0))
        elif action == "succ":
            operand = values.pop()
            if not isinstance(operand, VNat):
                raise RumEvalError(f"non-Nat successor at node {node.id}")
            values.append(VNat(operand.n + 1))
        elif action == "count":
            count = values.pop()
            if not isinstance(count, VNat):
                raise RumEvalError(f"non-Nat count at node {node.id}")
            work.extend(
                ((node, {}, "step", count.n), (node.children[1], env, "visit", 0))
            )
        elif action == "step":
            if remaining:
                assert node.binder is not None
                work.extend(
                    (
                        (node, {}, "step", remaining - 1),
                        (node.children[2], {node.binder: values.pop()}, "visit", 0),
                    )
                )
        elif action == "select":
            pred = values.pop()
            if not isinstance(pred, (VTrue, VFalse)):
                raise RumEvalError(f"non-Boolean condition at node {node.id}")
            work.append(
                (node.children[1 if isinstance(pred, VTrue) else 2], env, "visit", 0)
            )
        elif node.kind == "If":
            work.extend(((node, env, "select", 0), (node.children[0], env, "visit", 0)))
        elif node.kind in ("Zero", "Numeral"):
            values.append(VNat(int(node.name or "0")))
        elif node.kind == "Succ":
            work.extend(((node, {}, "succ", 0), (node.children[0], env, "visit", 0)))
        elif node.kind == "Iter":
            work.extend(((node, env, "count", 0), (node.children[0], env, "visit", 0)))
        elif node.kind == "Var":
            if node.binder is None or node.binder not in env:
                raise RumEvalError(f"unbound variable at node {node.id}")
            values.append(env[node.binder])
        elif node.kind == "True":
            values.append(VTrue())
        elif node.kind == "False":
            values.append(VFalse())
        elif node.kind == "Fun":
            values.append(VClosure(node, tuple((k, env[k]) for k in node.ctx)))
        elif node.kind == "App":
            fn_node, arg_node = node.children
            work.extend(
                (
                    (node, {}, "apply", 0),
                    (arg_node, env, "visit", 0),
                    (fn_node, env, "visit", 0),
                )
            )
        else:
            raise RumEvalError(f"unknown term at node {node.id}")
    return values[0]


def evaluate(
    program: TypedProgram,
    args: Sequence[Value] = (),
    *,
    holes: Mapping[str, Callable[[Value], Value]] | None = None,
) -> Value:
    if holes:
        raise ValueError("this program declares no holes")
    try:
        verify_tir(program)
    except IrViolation as err:
        raise RumEvalError(str(err)) from err
    result = _run(program.root, {})
    for arg in args:
        result = _run(*_enter(result, arg))
    return result
