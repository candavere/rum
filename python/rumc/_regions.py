"""Typed lexical lowering. Outer values enter a branch only through its parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from blake3 import blake3

from .errors import RumError
from .frontend import BOOL, Node, Type, TypedProgram
from .lir import (
    RUM_IR_VERSION,
    Buffer,
    Layout,
    Op,
    Region,
    Slot,
    canonical,
    dim,
    shape,
    verify_lir,
)
from .normalize import normalize


@dataclass(frozen=True)
class _Value:
    ref: int
    ty: Type


# A positive key names a source binding (including zero); a negative key
# names a DAG node whose result is passed across a conditional boundary.
def _key(node: Node) -> int:
    return -1 - id(node)


def _must(root: Node, env: dict[int, _Value]) -> dict[int, Node]:
    """First-order DAG computations needed on *every* execution path."""
    memo: dict[int, dict[int, Node]] = {}

    def visit(n: Node) -> dict[int, Node]:
        key = _key(n)
        if key not in memo:
            nodes: dict[int, Node] = {}
            if key not in env:
                if n.kind == "If":
                    c, t, f = n.children
                    nodes.update(visit(c))
                    right = visit(f)
                    nodes.update({k: v for k, v in visit(t).items() if k in right})
                elif n.kind != "Fun":
                    for child in n.children:
                        nodes.update(visit(child))
            if n.ty.kind != "Fun" and n.kind not in ("True", "False", "Var") and n.ctx:
                nodes[key] = n
            memo[key] = nodes
        return memo[key]

    return visit(root)


def _captures(node: Node, env: dict[int, _Value]) -> list[int]:
    """Identify explicit captures, stopping at previously shared expressions."""
    seen: set[int] = set()
    keys: dict[int, None] = {}
    todo = [node]
    while todo:
        current = todo.pop()
        key = _key(current)
        if key in seen:
            continue
        seen.add(key)
        if key in env:
            keys[key] = None
        elif current.kind == "Var":
            assert current.binder is not None
            if current.binder in env:
                keys[current.binder] = None
        else:
            todo.extend(reversed(current.children))
    return list(keys)


def _coords(n: Node, env: dict[int, tuple[int, ...]]) -> tuple[int, ...]:
    """Exact active coordinates for a finite function on basis arguments.

    A linear closure may have multiple nonzero matrix entries; preserve sums
    through application. Only used to materialize internal higher-order values.
    """
    if _key(n) in env:
        return env[_key(n)]
    if n.kind == "Var":
        assert n.binder is not None
        return env[n.binder]
    if n.kind in ("True", "False"):
        return (0 if n.kind == "True" else 1,)
    if n.kind == "If":
        cond, yes, no = n.children
        return tuple(
            k for i in _coords(cond, env) for k in _coords(yes if i == 0 else no, env)
        )
    if n.kind == "App":
        fn, arg = n.children
        cols = dim(arg.ty)
        xs = _coords(arg, env)
        return tuple(
            row // cols for row in _coords(fn, env) for x in xs if row % cols == x
        )
    assert n.ty.arg is not None and n.binder is not None
    cols = dim(n.ty.arg)
    return tuple(
        i * cols + j
        for j in range(cols)
        for i in _coords(n.children[0], {**env, n.binder: (j,)})
    )


class _Budget:
    def __init__(self, root: Node, max_dense: int, max_ops: int) -> None:
        self.root = root
        self.dense = max_dense
        self.ops = max_ops
        self.used = 0
        self.buffers: list[Buffer] = []

    def reserve(self, n: int) -> None:
        if n > self.dense:
            raise RumError(
                "R0402",
                f"materialization needs {n} elements, budget {self.dense}",
                self.root.span,
                "Use a factored function or raise max_dense_elems.",
            )


class _Scope:
    def __init__(self, budget: _Budget) -> None:
        self.budget = budget
        self.plan: list[Op] = []

    def emit(self, op: Op) -> _Value:
        self.budget.used += 1
        if self.budget.used > self.budget.ops:
            raise RumError(
                "R0405",
                f"plan needs at least {self.budget.used} operations, budget {self.budget.ops}",
                self.budget.root.span,
                "Pass a function input or raise max_plan_ops.",
            )
        if op.tag not in ("Input", "Param", "Reshape", "Output"):
            self.budget.reserve(prod(op.shape))
        assert op.ty is not None
        self.plan.append(op)
        return _Value(len(self.plan) - 1, op.ty)

    def reshape(self, v: _Value, target: tuple[int, ...]) -> _Value:
        if self.plan[v.ref].shape == target:
            return v
        return self.emit(Op("Reshape", (v.ref,), target, ty=v.ty))

    def apply(self, fn: _Value, arg: _Value) -> _Value:
        result = fn.ty.result
        assert result is not None and fn.ty.arg == arg.ty
        flat = self.reshape(arg, (dim(arg.ty),))
        out = self.emit(
            Op(
                "Einsum",
                (fn.ref, flat.ref),
                (dim(result),),
                spec="...ij,...j->...i",
                ty=result,
            )
        )
        return self.reshape(out, shape(result))

    def closure(self, n: Node, env: dict[int, _Value]) -> _Value:
        # Abstract free variables as additional axes, contract each exactly
        # once. No unknown runtime value is folded or read at compile time.
        keys = _captures(n, env)
        ty = n.ty
        for k in reversed(keys):
            ty = Type("Fun", env[k].ty, ty)
        self.budget.reserve(dim(ty))
        entries: list[tuple[int, int]] = []

        def column(
            i: int, bound: dict[int, tuple[int, ...]], offset: int, stride: int
        ) -> None:
            if i == len(keys):
                for row in _coords(n, bound):
                    entries.append((row * stride + offset, 1))
                return
            k = keys[i]
            for j in range(dim(env[k].ty)):
                column(
                    i + 1,
                    {**bound, k: (j,)},
                    offset + j * stride,
                    stride * dim(env[k].ty),
                )

        column(0, {}, 0, 1)
        name = f"matrix_{len(self.budget.buffers)}"
        self.budget.buffers.append(Buffer(name, shape(ty), tuple(sorted(entries))))
        value = self.emit(Op("ConstTensor", (), shape(ty), buf=name, ty=ty))
        for k in keys:
            value = self.apply(value, env[k])
        return value

    def expr(
        self, n: Node, env: dict[int, _Value], pending: tuple[_Value, ...] = ()
    ) -> _Value:
        if _key(n) in env:
            value = env[_key(n)]
        elif n.kind == "Var":
            assert n.binder is not None
            value = env[n.binder]
        elif n.kind in ("True", "False"):
            value = self.emit(
                Op("Basis", (), (2,), index=0 if n.kind == "True" else 1, ty=BOOL)
            )
        elif n.kind == "App":
            fn, arg = n.children
            return self.expr(fn, env, (self.expr(arg, env), *pending))
        elif n.kind == "Fun":
            if not pending:
                return self.closure(n, env)
            assert n.binder is not None
            return self.expr(n.children[0], {**env, n.binder: pending[0]}, pending[1:])
        else:
            assert n.kind == "If"
            cond, left, right = n.children
            selector = self.expr(cond, env)
            # Outermost shared subexpressions first, skipping their children.
            shared = _must(right, env)
            captures = dict(env)
            covered: set[int] = set()
            for k, node in reversed(_must(left, env).items()):
                if k in shared and k not in env and covered.isdisjoint(node.ctx):
                    captures[k] = self.expr(node, env)
                    covered.update(node.ctx)
            keys = _captures(left, captures)
            assert set(keys) == set(_captures(right, captures))
            outer = tuple(captures[k] for k in keys) + pending
            signature = tuple(
                Slot(f"p{i}", v.ty, shape(v.ty)) for i, v in enumerate(outer)
            )
            branches: list[Region] = []
            for branch in (left, right):
                child = _Scope(self.budget)
                args = tuple(
                    child.emit(Op("Param", (), s.shape, slot=i, ty=s.ty))
                    for i, s in enumerate(signature)
                )
                local = dict(zip(keys, args[: len(keys)], strict=True))
                answer = child.expr(branch, local, args[len(keys) :])
                branches.append(Region(signature, tuple(child.plan), answer.ref))
            return self.emit(
                Op(
                    "IfRegion",
                    (selector.ref, *(v.ref for v in outer)),
                    shape(answer.ty),
                    ty=answer.ty,
                    branches=tuple(branches),
                )
            )
        for arg in pending:
            value = self.apply(value, arg)
        return value


def lower(program: TypedProgram, max_dense: int, max_ops: int) -> Layout:
    normalized = normalize(program, max_dense_elems=max_dense, max_plan_ops=max_ops)
    scope = _Scope(_Budget(normalized.root, max_dense, max_ops))
    slots: list[Slot] = []
    args: list[_Value] = []
    ty = program.ty
    surface = program.root
    while ty.arg is not None and ty.result is not None:
        index = len(slots)
        name = surface.name if surface.kind == "Fun" else None
        if surface.kind == "Fun":
            surface = surface.children[0]
        slots.append(Slot(name or f"arg{index}", ty.arg, shape(ty.arg)))
        args.append(scope.emit(Op("Input", (), shape(ty.arg), slot=index, ty=ty.arg)))
        ty = ty.result
    out = scope.expr(normalized.root, {}, tuple(args))
    scope.emit(Op("Output", (out.ref,), shape(ty), ty=ty))
    raw = Layout(
        RUM_IR_VERSION,
        tuple(slots),
        Slot("result", ty, shape(ty)),
        tuple(scope.budget.buffers),
        tuple(scope.plan),
        (),
        "",
    )
    layout = replace(raw, hash=blake3(canonical(raw)).hexdigest())
    verify_lir(layout)
    return layout
