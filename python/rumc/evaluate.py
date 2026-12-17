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

    holes: tuple[tuple[str, Callable[[Value], Value]], ...] = ()

    def __call__(self, value: Value) -> Value:
        result = _enter(self, value)
        return _run(*result) if isinstance(result, tuple) else result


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


@dataclass(frozen=True, slots=True)
class _Scope:
    bindings: dict[int, Value]
    holes: tuple[tuple[str, Callable[[Value], Value]], ...]


def _enter(fn: Value, value: Value) -> tuple[Node, _Scope] | Value:
    if not isinstance(fn, VClosure):
        raise TypeError("cannot apply a non-function value")
    if _type(value) != fn.fn.ty.arg:
        raise TypeError(f"expected {fn.fn.ty.arg}, found {_type(value)}")
    if fn.fn.kind == "Extern":
        name = fn.fn.name
        assert name is not None
        result = dict(fn.holes)[name](value)
        if _type(result) != fn.fn.ty.result:
            raise TypeError(
                f"extern {name} expected result {fn.fn.ty.result}, found {_type(result)}"
            )
        return result
    if fn.fn.binder is None:
        raise RumEvalError("function is missing a binder")
    env = dict(fn.captured)
    env[fn.fn.binder] = value
    return fn.fn.children[0], _Scope(env, fn.holes)


def _run(root: Node, bindings: _Scope) -> Value:
    # Iteration's continuation holds the remaining count, not an unrolled
    # stack of applications. No Python recursion or artificial Nat cutoff.
    work: list[tuple[Node, _Scope, str, int]] = [(root, bindings, "visit", 0)]
    values: list[Value] = []
    while work:
        node, env, action, remaining = work.pop()
        if action == "apply":
            arg, fn = values.pop(), values.pop()
            target = _enter(fn, arg)
            if isinstance(target, tuple):
                body, scope = target
                work.append((body, scope, "visit", 0))
            else:
                values.append(target)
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
                ((node, env, "step", count.n), (node.children[1], env, "visit", 0))
            )
        elif action == "step":
            if remaining:
                assert node.binder is not None
                work.extend(
                    (
                        (node, env, "step", remaining - 1),
                        (
                            node.children[2],
                            _Scope({node.binder: values.pop()}, env.holes),
                            "visit",
                            0,
                        ),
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
            work.extend(((node, env, "succ", 0), (node.children[0], env, "visit", 0)))
        elif node.kind == "Iter":
            work.extend(((node, env, "count", 0), (node.children[0], env, "visit", 0)))
        elif node.kind == "Var":
            if node.binder is None or node.binder not in env.bindings:
                raise RumEvalError(f"unbound variable at node {node.id}")
            values.append(env.bindings[node.binder])
        elif node.kind == "True":
            values.append(VTrue())
        elif node.kind == "False":
            values.append(VFalse())
        elif node.kind in ("Fun", "Extern"):
            values.append(
                VClosure(node, tuple((k, env.bindings[k]) for k in node.ctx), env.holes)
            )
        elif node.kind == "App":
            fn_node, arg_node = node.children
            work.extend(
                (
                    (node, env, "apply", 0),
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
    """Evaluate the source with explicit, deterministic functions for its externs.

    Programs with externs go beyond the papers' theorems, including when
    external functions run inside an iteration.
    """
    try:
        verify_tir(program)
    except IrViolation as err:
        raise RumEvalError(str(err)) from err
    supplied = dict(holes or {})
    names = {spec.name for spec in program.externs}
    if names != supplied.keys():
        raise ValueError(
            f"missing holes: {sorted(names - supplied.keys())}; extra holes: {sorted(supplied.keys() - names)}"
        )
    for name, function in supplied.items():
        if not callable(function):
            raise TypeError(f"extern {name} must be callable")
    result = _run(program.root, _Scope({}, tuple(supplied.items())))
    for arg in args:
        if not isinstance(result, VClosure):
            raise TypeError("cannot apply a non-function value")
        result = result(arg)
    return result
