"""Deterministic evaluation of typed source before normalization, independent of torch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .errors import RumEvalError
from .frontend import BOOL, IrViolation, Node, Type, TypedProgram, verify_tir


@dataclass(frozen=True, slots=True)
class VTrue:
    pass


@dataclass(frozen=True, slots=True)
class VFalse:
    pass


@dataclass(frozen=True, slots=True)
class VVec:
    data: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class VClosure:
    fn: Node
    captured: tuple[tuple[int, Value], ...]

    def __call__(self, value: Value) -> Value:
        return _run(*_enter(self, value))


Value = VTrue | VFalse | VVec | VClosure


def _type(value: object) -> Type:
    if isinstance(value, (VTrue, VFalse)):
        return BOOL
    if isinstance(value, VVec):
        return Type("Vec", size=len(value.data))
    if isinstance(value, VClosure):
        return value.fn.ty
    raise TypeError(
        "use VTrue(), VFalse(), VVec(data) or a function returned by evaluate"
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
    work: list[tuple[Node | None, dict[int, Value], bool]] = [(root, bindings, False)]
    values: list[Value] = []
    while work:
        node, env, selecting = work.pop()
        if node is None:
            arg, fn = values.pop(), values.pop()
            body, scope = _enter(fn, arg)
            work.append((body, scope, False))
        elif selecting:
            pred = values.pop()
            if not isinstance(pred, (VTrue, VFalse)):
                raise RumEvalError(f"non-Boolean condition at node {node.id}")
            work.append(
                (node.children[1 if isinstance(pred, VTrue) else 2], env, False)
            )
        elif node.kind == "If":
            work.extend(((node, env, True), (node.children[0], env, False)))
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
                ((None, {}, False), (arg_node, env, False), (fn_node, env, False))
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
