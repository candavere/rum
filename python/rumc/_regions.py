"""Typed lexical lowering. Outer values enter a branch only through its parameters."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass, replace
from itertools import product
from math import prod

from blake3 import blake3

from .errors import RumError
from .frontend import BOOL, NAT, Node, Type, TypedProgram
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


def _must(
    root: Node,
    env: dict[int, _Value],
    shared: frozenset[int],
    applications: int,
) -> dict[int, Node]:
    """First-order DAG computations needed on every path through the branch.

    Lowering feeds pending arguments through a conditional and directly into
    its branch lambdas. A computation underneath one of those lambdas can be
    shared here, but only if it does not depend on that lambda's local.
    """
    memo: dict[tuple[int, int], dict[int, Node]] = {}
    todo = [(root, applications, False)]
    while todo:
        n, pending, done = todo.pop()
        key = _key(n)
        judgment = (key, pending)
        if judgment in memo:
            continue
        if key in env:
            children: tuple[tuple[Node, int], ...] = ()
        elif n.kind == "Fun":
            children = ((n.children[0], pending - 1),) if pending else ()
        elif n.kind == "If":
            cond, yes, no = n.children
            children = ((cond, 0), (yes, pending), (no, pending))
        else:
            # The step graph executes in a separate lexical region.
            children = tuple(
                (child, 0)
                for child in (n.children[:2] if n.kind == "Iter" else n.children)
            )
        if not done and children:
            todo.append((n, pending, True))
            todo.extend((child, args, False) for child, args in reversed(children))
            continue
        nodes: dict[int, Node] = {}
        if n.kind == "If" and children:
            cond, yes, no = n.children
            nodes.update(memo[(_key(cond), 0)])
            right = memo[(_key(no), pending)]
            left = memo[(_key(yes), pending)]
            nodes.update({k: v for k, v in left.items() if k in right})
        else:
            for child, args in children:
                nodes.update(memo[(_key(child), args)])
        if n.kind == "Fun":
            nodes = {k: v for k, v in nodes.items() if n.binder not in v.ctx}
        if (
            n.ty.kind != "Fun"
            and n.kind not in ("True", "False", "Var", "Zero", "Numeral")
            and (n.ctx or n.id in shared)
        ):
            nodes[key] = n
        memo[judgment] = nodes
    return memo[(_key(root), applications)]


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


@dataclass(frozen=True)
class _Projection:
    coords: tuple[int, ...]
    support: int = 0  # Zero for types other than Nat.


_ProjectionEnv = dict[int, _Projection]


def _basis_step(
    n: Node, env: _ProjectionEnv, budget: _Budget
) -> Generator[tuple[Node, _ProjectionEnv], _Projection, _Projection]:
    budget.basis_step()
    if _key(n) in env:
        return env[_key(n)]
    if n.kind == "Var":
        assert n.binder is not None
        return env[n.binder]
    if n.kind in ("True", "False"):
        return _Projection((0 if n.kind == "True" else 1,))
    if n.kind in ("Zero", "Numeral"):
        index = int(n.name or "0")
        budget.check_support(index + 1)
        return _Projection((index,), index + 1)
    if n.kind == "Succ":
        x = yield (n.children[0], env)
        budget.check_support(x.support + 1)
        return _Projection(tuple(i + 1 for i in x.coords), x.support + 1)
    if n.kind == "Iter":
        count, base, step = n.children
        assert n.binder is not None
        weights = yield (count, env)
        state = yield (base, env)
        used = Counter(weights.coords)
        out: list[int] = []
        longest = 0
        # A zero weight hides coefficients, not the shape of an evaluated
        # state. Only skip unused tails when the state and step are finite.
        horizon = (
            weights.support
            if n.ty == NAT or budget.has_nat(step)
            else max(used, default=-1) + 1
        )
        for index in range(horizon):
            longest = max(longest, state.support)
            if used[index]:
                budget.basis_step(used[index] * len(state.coords))
                out.extend(state.coords * used[index])
            if index + 1 < horizon:
                state = yield (step, {n.binder: state})
        return _Projection(tuple(out), longest if n.ty == NAT else 0)
    if n.kind == "If":
        cond, yes, no = n.children
        axes = (yield (cond, env)).coords
        out: list[int] = []
        if budget.has_nat(yes) or budget.has_nat(no):
            # Runtime evaluates both region bodies. Propagate their lengths
            # even when a basis selector gives one branch zero weight.
            left = yield (yes, env)
            right = yield (no, env)
            for i in axes:
                out.extend((left if i == 0 else right).coords)
            return _Projection(tuple(out), max(left.support, right.support))
        for i in axes:
            out.extend((yield (yes if i == 0 else no, env)).coords)
        return _Projection(tuple(out))
    if n.kind == "App":
        fn, arg = n.children
        cols = dim(arg.ty)
        xs = (yield (arg, env)).coords
        if not xs and not budget.has_nat(fn):
            return _Projection(())
        matrix = (yield (fn, env)).coords
        budget.basis_step(len(matrix) * len(xs))
        return _Projection(
            tuple(row // cols for row in matrix for x in xs if row % cols == x)
        )
    assert n.ty.arg is not None and n.binder is not None
    if not dim(n.ty):
        return _Projection(())
    cols = dim(n.ty.arg)
    budget.basis_step(cols)
    entries: list[int] = []
    for j in range(cols):
        rows = yield (n.children[0], {**env, n.binder: _Projection((j,))})
        entries.extend(i * cols + j for i in rows.coords)
    return _Projection(tuple(entries))


def _coords(
    n: Node, env: dict[int, tuple[int, ...]], budget: _Budget
) -> tuple[int, ...]:
    """Evaluate projected coordinates and validate Nat supports via a work stack."""
    # External projection inputs are finite; any Nat state transfer is
    # internal to the evaluator and carries its own support above.
    bindings = {key: _Projection(coords) for key, coords in env.items()}
    stack = [_basis_step(n, bindings, budget)]
    value: _Projection | None = None
    while stack:
        try:
            task = stack[-1]
            node, bindings = next(task) if value is None else task.send(value)
        except StopIteration as done:
            value = done.value
            stack.pop()
        else:
            stack.append(_basis_step(node, bindings, budget))
            value = None
    assert isinstance(value, _Projection)
    return value.coords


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
        self.max_nat_support = max_nat_support
        self.shared = shared
        self.dense = max_dense
        self.ops = max_ops
        self.used = 0
        self.basis_ops = 0
        self.dense_buffers = 0
        self.power_elems = 0
        self.power_ops = 0
        self.buffers: list[Buffer] = []
        self.holes: dict[str, int] = {}
        self.external: dict[int, bool] = {}
        self._nat: dict[int, bool] = {}
        self.has_nat(root)

    def has_nat(self, root: Node) -> bool:
        """Find Nat work, validating literal and iteration boundaries once."""
        todo = [(root, False)]
        while todo:
            node, done = todo.pop()
            key = _key(node)
            if key in self._nat:
                continue
            if node.children and not done:
                todo.append((node, True))
                todo.extend((c, False) for c in reversed(node.children))
                continue
            if node.kind in ("Zero", "Numeral"):
                self.check_support(int(node.name or "0") + 1)
            if node.kind == "Iter" and node.ty.kind == "Fun":
                dim(node.ty)  # Its state passes between explicit invocations.
            self.external[key] = node.kind == "Extern" or any(
                self.external[_key(child)] for child in node.children
            )
            self._nat[key] = node.ty == NAT or any(
                self._nat[_key(c)] for c in node.children
            )
        return self._nat[_key(root)]

    def check_support(self, length: int) -> None:
        if length > self.max_nat_support:
            raise RumError(
                "R0404",
                f"natural needs {length} coordinates, budget {self.max_nat_support}",
                self.root.span,
                "Raise max_nat_support.",
            )

    def basis_step(self, count: int = 1) -> None:
        self.basis_ops += count
        if self.basis_ops > self.ops:
            raise RumError(
                "R0405",
                f"closure coordinate evaluation exceeded {self.ops} steps",
                self.root.span,
                "Pass a function input or raise max_plan_ops.",
            )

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
                f"plan needs at least {self.budget.used} operations, budget {self.budget.ops}; exceeded while emitting {op.tag} in a {self.budget.root.kind} term",
                self.budget.root.span,
                "Pass a function input or raise max_plan_ops.",
            )
        if op.ty != NAT and op.tag not in ("Input", "Param", "Reshape", "Output"):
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
        self.budget.reserve(self.budget.dense_buffers + dim(ty))
        self.budget.dense_buffers += dim(ty)
        entries: list[tuple[int, int]] = []

        def column(
            i: int, bound: dict[int, tuple[int, ...]], offset: int, stride: int
        ) -> None:
            if i == len(keys):
                for row in _coords(n, bound, self.budget):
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

        if dim(ty):
            column(0, {}, 0, 1)
        name = f"matrix_{len(self.budget.buffers)}"
        self.budget.buffers.append(Buffer(name, shape(ty), tuple(sorted(entries))))
        value = self.emit(Op("ConstTensor", (), shape(ty), buf=name, ty=ty))
        for k in keys:
            value = self.apply(value, env[k])
        return value

    def factors(
        self,
        head: _Value,
        terms: tuple[Node, ...],
        env: dict[int, _Value],
        pending: tuple[_Value, ...],
    ) -> _Value:
        """Contract a whole application spine against a boundary function."""
        operands: list[_Value] = []
        factors: list[list[tuple[int, tuple[int, ...]]]] = []
        ty = head.ty
        for node in terms:
            assert ty.arg == node.ty and ty.result is not None
            ty = ty.result
            keys = _captures(node, env)
            captures = tuple(env[k] for k in keys)
            operands.extend(captures)
            bounds = tuple(dim(v.ty) for v in captures)
            self.budget.basis_step(prod(bounds))
            entries: list[tuple[int, tuple[int, ...]]] = []
            for coords in product(*(range(d) for d in bounds)):
                columns = _coords(
                    node,
                    {k: (j,) for k, j in zip(keys, coords, strict=True)},
                    self.budget,
                )
                self.budget.basis_step(len(columns))
                entries.extend((column, coords) for column in columns)
            factors.append(entries)
        for value in pending:
            assert ty.arg == value.ty and ty.result is not None
            ty = ty.result
            operands.append(value)
            size = dim(value.ty)
            self.budget.basis_step(size)
            factors.append([(j, (j,)) for j in range(size)])
        dimensions = tuple(dim(n.ty) for n in terms) + tuple(dim(v.ty) for v in pending)
        self.budget.basis_step(
            prod(len(f) for f in factors) * (len(factors) + len(operands) + 1)
        )
        rows: list[tuple[int, ...]] = []
        for assignment in product(*factors):
            offset = 0
            stride = 1
            for (j, _), width in zip(assignment[1:], dimensions[1:], strict=True):
                offset += j * stride
                stride *= width
            rows.append(
                (
                    assignment[0][0],
                    offset,
                    *(j for _, indices in assignment for j in indices),
                )
            )
        return self.emit(
            Op(
                "ContractFactors",
                (head.ref, *(v.ref for v in operands)),
                shape(ty),
                ty=ty,
                spine=len(factors),
                rows=tuple(sorted(rows)),
            )
        )

    def expr(
        self, n: Node, env: dict[int, _Value], pending: tuple[_Value, ...] = ()
    ) -> Generator[_LowerTask, _Value, _Value]:
        if _key(n) in env:
            value = env[_key(n)]
        elif n.kind == "Var":
            assert n.binder is not None
            value = env[n.binder]
        elif n.kind == "Extern":
            assert (
                n.name is not None and n.ty.arg is not None and n.ty.result is not None
            )
            index = self.budget.holes[n.name]
            domain, codomain = n.ty.arg, n.ty.result
            if pending:
                value = self.emit(
                    Op(
                        "Hole",
                        (pending[0].ref,),
                        shape(codomain),
                        slot=index,
                        ty=codomain,
                    )
                )
                pending = pending[1:]
            else:
                # A finite first-class function crosses a tensor boundary.
                # Build its columns at invocation time, not from a test link.
                param = Slot("arg", domain, shape(domain))
                child = _Scope(self.budget)
                x = child.emit(Op("Param", (), param.shape, slot=0, ty=domain))
                y = child.emit(
                    Op("Hole", (x.ref,), shape(codomain), slot=index, ty=codomain)
                )
                graph = Region((param,), tuple(child.plan), y.ref)
                value = self.emit(
                    Op("LambdaRegion", (), shape(n.ty), ty=n.ty, branches=(graph,))
                )
        elif n.kind in ("True", "False"):
            value = self.emit(
                Op("Basis", (), (2,), index=0 if n.kind == "True" else 1, ty=BOOL)
            )
        elif n.kind in ("Zero", "Numeral"):
            index = int(n.name or "0")
            self.budget.check_support(index + 1)
            value = self.emit(Op("Basis", (), shape(NAT), ty=NAT, index=index))
        elif n.kind == "Succ":
            operand = yield (self, n.children[0], env, ())
            value = self.emit(Op("Shift", (operand.ref,), shape(NAT), ty=NAT))
        elif n.kind == "Iter":
            count, base, step = n.children
            assert n.binder is not None
            state = Slot("state", n.ty, shape(n.ty))
            num = yield (self, count, env, ())
            initial = yield (self, base, env, ())
            body = _Scope(self.budget)
            param = body.emit(Op("Param", (), state.shape, slot=0, ty=n.ty))
            result = yield (body, step, {n.binder: param}, ())
            region = Region((state,), tuple(body.plan), result.ref)
            op = Op(
                "Unfold",
                (num.ref, initial.ref),
                state.shape,
                ty=n.ty,
                branches=(region,),
            )
            if n.ty != NAT:
                from ._nat import with_powers

                op = with_powers(op, n, self)
            value = self.emit(op)
        elif n.kind == "App":
            fn, arg = n.children
            out_ty = n.ty
            for pv in pending:
                assert out_ty.arg == pv.ty and out_ty.result is not None
                out_ty = out_ty.result
            terms = [arg]
            head = fn
            while head.kind == "App" and _key(head) not in env:
                head, item = head.children
                terms.append(item)
            # Static coordinate tables only exist for finite inputs. If a
            # term depends on an open Nat, compute its value directly instead
            # of indexing a fictitious finite basis for its capture.
            if self.budget.external[_key(n)] or any(
                env[k].ty == NAT for k in _captures(arg, env)
            ):
                dynamic = yield (self, arg, env, ())
                return (yield (self, fn, env, (dynamic, *pending)))
            if (
                out_ty.kind != "Fun"
                and (head.kind == "Var" or _key(head) in env)
                and not any(
                    env[k].ty == NAT for t in terms[1:] for k in _captures(t, env)
                )
                and any(t.ty.kind == "Fun" and t.kind != "Var" for t in terms)
            ):
                boundary = yield (self, head, env, ())
                return self.factors(boundary, tuple(reversed(terms)), env, pending)
            if arg.ty.kind == "Fun" and arg.kind != "Var" and out_ty.kind != "Fun":
                fn_value = yield (self, fn, env, ())
                keys = _captures(arg, env)
                captures = tuple(env[k] for k in keys)
                bounds = tuple(dim(v.ty) for v in captures)
                pending_dims = tuple(dim(v.ty) for v in pending)
                combinations = prod(pending_dims)
                self.budget.basis_step(prod(bounds))
                rows: list[tuple[int, ...]] = []
                if all(bounds):
                    for assignment in product(*(range(d) for d in bounds)):
                        bindings = {
                            k: (i,) for k, i in zip(keys, assignment, strict=True)
                        }
                        columns = _coords(arg, bindings, self.budget)
                        self.budget.basis_step(
                            len(columns) * combinations * (1 + len(keys) + len(pending))
                        )
                        for curried in product(*(range(d) for d in pending_dims)):
                            rows.extend((col, *assignment, *curried) for col in columns)
                return self.emit(
                    Op(
                        "ContractCaptured",
                        (
                            fn_value.ref,
                            *(v.ref for v in captures),
                            *(v.ref for v in pending),
                        ),
                        shape(out_ty),
                        ty=out_ty,
                        spine=len(pending),
                        rows=tuple(sorted(rows)),
                    )
                )
            arg_value = yield (self, arg, env, ())
            return (yield (self, fn, env, (arg_value, *pending)))
        elif n.kind == "Fun":
            if not pending:
                body = n.children[0]
                if body.kind == "App":
                    f, x = body.children
                    if (
                        x.kind == "Var"
                        and x.binder == n.binder
                        and n.binder not in f.ctx
                    ):
                        return (yield (self, f, env, ()))
                # The formal domain and codomain are finite, but a lexical
                # capture may have a varying support. Introduce an explicit
                # scope for its columns, binding the formal argument last.
                keys = _captures(n, env)
                if self.budget.external[_key(n)] or any(env[k].ty == NAT for k in keys):
                    assert n.ty.arg is not None and n.binder is not None
                    result_shape = shape(n.ty)
                    self.budget.reserve(prod(result_shape))
                    signature = tuple(
                        Slot(f"p{i}", env[k].ty, shape(env[k].ty))
                        for i, k in enumerate(keys)
                    ) + (Slot("arg", n.ty.arg, shape(n.ty.arg)),)
                    region_scope = _Scope(self.budget)
                    bindings = {
                        k: region_scope.emit(
                            Op("Param", (), slot.shape, slot=i, ty=slot.ty)
                        )
                        for i, (k, slot) in enumerate(
                            zip((*keys, n.binder), signature, strict=True)
                        )
                    }
                    result = yield (region_scope, body, bindings, ())
                    graph = Region(signature, tuple(region_scope.plan), result.ref)
                    return self.emit(
                        Op(
                            "LambdaRegion",
                            tuple(env[k].ref for k in keys),
                            result_shape,
                            ty=n.ty,
                            branches=(graph,),
                        )
                    )
                return self.closure(n, env)
            assert n.binder is not None
            return (
                yield (self, n.children[0], {**env, n.binder: pending[0]}, pending[1:])
            )
        else:
            assert n.kind == "If"
            cond, left, right = n.children
            selector = yield (self, cond, env, ())
            # Outermost shared subexpressions first, skipping their children.
            shared = _must(right, env, self.budget.shared, len(pending))
            captures = dict(env)
            covered: set[int] = set()
            descendants: set[int] = set()
            for k, node in reversed(
                _must(left, env, self.budget.shared, len(pending)).items()
            ):
                if (
                    k in shared
                    and k not in env
                    and k not in descendants
                    and covered.isdisjoint(node.ctx)
                ):
                    captures[k] = yield (self, node, env, ())
                    covered.update(node.ctx)
                    todo = list(node.children)
                    while todo:
                        inner = todo.pop()
                        ik = _key(inner)
                        if ik not in descendants:
                            descendants.add(ik)
                            todo.extend(inner.children)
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
                answer = yield (child, branch, local, args[len(keys) :])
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


_LowerTask = tuple[_Scope, Node, dict[int, _Value], tuple[_Value, ...]]


def _literal_weights(budget: _Budget, root: tuple[Op, ...]) -> tuple[Op, ...]:
    """Store finite branch literals as weights when the full set fits.

    A compact basis index remains valid when the budget is tight. Nat
    literals are symbolic, and iteration has its own constant folding pass.
    """
    if budget.has_nat(budget.root):
        return root
    plans = [root]
    count = 0
    for plan in plans:
        for op in plan:
            plans.extend(region.plan for region in op.branches)
            if op.tag == "Basis" and op.ty == BOOL:
                count += 1
    if count == 0 or budget.dense_buffers + 2 * count > budget.dense:
        return root
    converted: dict[int, tuple[Op, ...]] = {}
    for plan in reversed(plans):
        ops: list[Op] = []
        for op in plan:
            if op.tag == "Basis" and op.ty == BOOL:
                name = f"literal_{len(budget.buffers)}"
                budget.buffers.append(Buffer(name, op.shape, ((op.index, 1),)))
                op = Op("ConstTensor", (), op.shape, buf=name, ty=BOOL)
            elif op.branches:
                op = replace(
                    op,
                    branches=tuple(
                        replace(r, plan=converted[id(r.plan)]) for r in op.branches
                    ),
                )
            ops.append(op)
        converted[id(plan)] = tuple(ops)
    return converted[id(root)]


def lower(
    program: TypedProgram, max_dense: int, max_ops: int, max_nat_support: int = 4096
) -> Layout:
    normalized = normalize(program, max_dense_elems=max_dense, max_plan_ops=max_ops)
    scope = _Scope(
        _Budget(
            normalized.root,
            max_dense,
            max_ops,
            getattr(normalized, "shared", frozenset()),
            max_nat_support,
        )
    )
    scope.budget.holes = {h.name: i for i, h in enumerate(program.externs)}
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
    stack = [scope.expr(normalized.root, {}, tuple(args))]
    value: _Value | None = None
    while stack:
        try:
            active = stack[-1]
            owner, node, environment, pending = (
                next(active) if value is None else active.send(value)
            )
        except StopIteration as step:
            value = step.value
            stack.pop()
        else:
            stack.append(owner.expr(node, environment, pending))
            value = None
    assert isinstance(value, _Value)
    out = value
    scope.emit(Op("Output", (out.ref,), shape(ty), ty=ty))
    plan = _literal_weights(scope.budget, tuple(scope.plan))
    raw = Layout(
        RUM_IR_VERSION,
        tuple(slots),
        Slot("result", ty, shape(ty)),
        tuple(scope.budget.buffers),
        plan,
        program.externs,
        "",
    )
    layout = replace(raw, hash=blake3(canonical(raw)).hexdigest())
    verify_lir(layout)
    return layout


# Shared with finite power construction. Both passes charge the same budget.
RegionScope = _Scope
coordinates = _coords
