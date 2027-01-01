"""Deterministic evaluation of typed source before normalization, independent of torch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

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


_Task = (
    tuple[Literal["visit", "resume"], Node, _Scope]
    | tuple[Literal["step"], Node, _Scope, int]
)


def _run(root: Node, bindings: _Scope) -> Value:
    # Iteration retains only the remaining count, not an unrolled stack.
    work: list[_Task] = [("visit", root, bindings)]
    values: list[Value] = []
    while work:
        task = work.pop()
        if task[0] == "step":
            _, node, env, remaining = task
            if remaining:
                assert node.binder is not None
                work.extend(
                    (
                        ("step", node, env, remaining - 1),
                        (
                            "visit",
                            node.children[2],
                            _Scope({node.binder: values.pop()}, env.holes),
                        ),
                    )
                )
            continue
        action, node, env = task
        if action == "resume":
            operand = values.pop()
            if node.kind == "App":
                target = _enter(values.pop(), operand)
                if isinstance(target, tuple):
                    work.append(("visit", *target))
                else:
                    values.append(target)
            elif node.kind == "Succ":
                if not isinstance(operand, VNat):
                    raise RumEvalError(f"non-Nat successor at node {node.id}")
                values.append(VNat(operand.n + 1))
            elif node.kind == "Iter":
                if not isinstance(operand, VNat):
                    raise RumEvalError(f"non-Nat count at node {node.id}")
                work.extend(
                    (("step", node, env, operand.n), ("visit", node.children[1], env))
                )
            else:
                if not isinstance(operand, (VTrue, VFalse)):
                    raise RumEvalError(f"non-Boolean condition at node {node.id}")
                work.append(
                    (
                        "visit",
                        node.children[1 if isinstance(operand, VTrue) else 2],
                        env,
                    )
                )
        elif node.kind in ("If", "Succ", "Iter"):
            work.extend((("resume", node, env), ("visit", node.children[0], env)))
        elif node.kind in ("Zero", "Numeral"):
            values.append(VNat(int(node.name or "0")))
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
                    ("resume", node, env),
                    ("visit", arg_node, env),
                    ("visit", fn_node, env),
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
    """Evaluate the source with explicit, deterministic functions for its externs."""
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
