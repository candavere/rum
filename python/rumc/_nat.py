"""Exact finite powers and support analysis before tensor materialization."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from blake3 import blake3

from .errors import RumError
from .frontend import NAT, Node
from .lir import Buffer, Layout, Op, canonical, verify_lir

if TYPE_CHECKING:
    from ._regions import RegionScope

_Coords = tuple[int, ...]
_Matrix = tuple[_Coords, ...]


def with_powers(op: Op, n: Node, scope: RegionScope) -> Op:
    budget = scope.budget
    if budget.power_ops >= budget.ops:
        return op
    mandatory = budget.basis_ops
    budget.basis_ops = budget.power_ops
    try:
        return _try_powers(op, n, scope)
    except RumError as error:
        if error.code != "R0405":
            raise
        # Optional coordinate work cannot cause an otherwise valid program
        # to fail its plan budget; use the body that was already lowered.
        return op
    finally:
        budget.power_ops = budget.basis_ops
        budget.basis_ops = mandatory


def _try_powers(op: Op, n: Node, scope: RegionScope) -> Op:
    """Store I, M, ..., M^(r-1) when M^r repeats an earlier power.

    Columns are sparse tuples, so closure composition is exact integer
    arithmetic. Do not silently round weights, or force a dense matrix
    on a program that fits only as a factored step.
    """
    from ._regions import coordinates

    budget = scope.budget
    size = prod(op.shape)
    _, _, body = n.children
    if (
        not size
        or size * size > budget.dense - budget.dense_buffers - budget.power_elems
    ):
        return op
    if n.binder is None or set(body.ctx) != {n.binder}:
        return op
    # Do not infer purity merely from the absence of free linear variables.
    todo = [body]
    seen: set[int] = set()
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.kind not in (
            "Var",
            "App",
            "True",
            "False",
            "Fun",
            "If",
            "Zero",
            "Numeral",
            "Succ",
            "Iter",
        ):
            return op
        todo.extend(node.children)
    step = tuple(
        tuple(sorted(coordinates(body, {n.binder: (i,)}, budget))) for i in range(size)
    )
    current = tuple((i,) for i in range(size))
    powers: dict[_Matrix, int] = {}
    entries: list[tuple[int, int]] = []
    while current not in powers:
        count = len(powers) + 1
        if (
            count * size * size
            > budget.dense - budget.dense_buffers - budget.power_elems
            or count > budget.max_nat_support
        ):
            return op
        budget.basis_step(size)
        powers[current] = count - 1
        following: list[_Coords] = []
        for j, rows in enumerate(current):
            if len(set(rows)) != len(rows):
                return op
            entries.extend((((count - 1) * size + i) * size + j, 1) for i in rows)
            budget.basis_step(sum(len(step[i]) for i in rows))
            following.append(tuple(sorted(r for i in rows for r in step[i])))
        current = tuple(following)
    name = f"powers_{len(budget.buffers)}"
    budget.power_elems += len(powers) * size * size
    budget.buffers.append(
        Buffer(name, (len(powers), size, size), tuple(sorted(entries)))
    )
    return replace(op, buf=name, cycle=powers[current])


@dataclass(frozen=True)
class _Fact:
    # None means a runtime input determines this length or coefficient.
    length: int | None = None
    coords: _Coords | None = None


def _fit_powers(raw: Layout, dense: int) -> Layout:
    # Required constant storage takes precedence regardless of lexical order.
    # Optional tables are whole buffers, so no indexes need rewriting.
    spare = dense - sum(
        prod(b.shape) for b in raw.buffers if not b.name.startswith("powers_")
    )
    omit: set[str] = set()
    for b in raw.buffers:
        if b.name.startswith("powers_"):
            size = prod(b.shape)
            if size > spare:
                omit.add(b.name)
            else:
                spare -= size
    if not omit:
        return raw
    scopes = [raw.plan]
    for scope in scopes:
        scopes.extend(b.plan for q in scope for b in q.branches)
    remapped: dict[int, tuple[Op, ...]] = {}
    for scope in reversed(scopes):
        remapped[id(scope)] = tuple(
            replace(q, buf="", cycle=-1)
            if q.tag == "Unfold" and q.buf in omit
            else replace(
                q,
                branches=tuple(
                    replace(b, plan=remapped[id(b.plan)]) for b in q.branches
                ),
            )
            if q.branches
            else q
            for q in scope
        )
    result = replace(
        raw,
        plan=remapped[id(raw.plan)],
        buffers=tuple(b for b in raw.buffers if b.name not in omit),
    )
    result = replace(result, hash=blake3(canonical(result)).hexdigest())
    verify_lir(result)
    return result


def finish(raw: Layout, limit: int, dense: int, max_ops: int) -> Layout:
    """Check static support lengths before replacing closed finite iter terms.

    Runtime lengths are always rechecked in forward. The step graph is
    validated even if the cached finite powers will avoid interpreting it.
    """
    if not any(op.ty == NAT or op.tag == "Unfold" or op.branches for op in raw.plan):
        return raw
    # Avoid revisiting pure finite plans without any natural operations.
    pending = list(raw.plan)
    while pending:
        op = pending.pop()
        if op.ty == NAT:
            break
        pending.extend(child for branch in op.branches for child in branch.plan)
    else:
        return raw

    raw = _fit_powers(raw, dense)

    # The result of an opaque map depends on its eventual link, even
    # when all the arguments of the map are closed terms.
    scopes = [raw.plan]
    for scope in scopes:
        scopes.extend(branch.plan for op in scope for branch in op.branches)
    opaque: set[int] = set()
    for scope in reversed(scopes):
        if any(
            op.tag == "Hole" or any(id(b.plan) in opaque for b in op.branches)
            for op in scope
        ):
            opaque.add(id(scope))
    # If externs are declared without any call site, no typed call graph
    # witnesses their dependencies. Skip this optional optimization.
    can_fold = not raw.holes or bool(opaque)
    stored = {b.name: b for b in raw.buffers}
    folds: dict[int, _Coords] = {}
    work = 0
    attempts = 0

    def inspect(
        plan: tuple[Op, ...], params: tuple[_Fact, ...], optional: bool = False
    ) -> Generator[tuple[tuple[Op, ...], tuple[_Fact, ...], bool], _Fact, _Fact]:
        nonlocal work, attempts
        facts: list[_Fact] = []
        closed: list[bool] = []
        for op in plan:
            if optional:
                attempts += 1
                if attempts > max_ops:
                    return _Fact()
            else:
                work += 1
            if work > max_ops * 4:
                raise RumError(
                    "R0405",
                    f"iteration analysis exceeded {max_ops * 4} operations",
                    hint="Reduce nested counts or raise max_plan_ops.",
                )
            args = [facts[i] for i in op.args]
            # A known Param can vary on the next iteration. Never erase its
            # linear use, even when its value is known for this invocation.
            closed.append(
                op.tag not in ("Input", "Param", "Hole")
                and all(closed[i] for i in op.args)
                and not any(id(branch.plan) in opaque for branch in op.branches)
            )
            f = _Fact()
            if op.tag == "Param":
                f = params[op.slot]
            elif op.tag == "Basis":
                f = _Fact(op.index + 1 if op.ty == NAT else None, (op.index,))
            elif op.tag == "ConstTensor":
                f = _Fact(coords=tuple(i for i, _ in stored[op.buf].entries))
            elif op.tag == "Shift":
                x = args[0]
                f = _Fact(
                    x.length + 1 if x.length is not None else None,
                    tuple(i + 1 for i in x.coords) if x.coords is not None else None,
                )
            elif op.tag == "Add":
                x, y = args
                f = _Fact(
                    max(x.length, y.length)
                    if x.length is not None and y.length is not None
                    else None,
                )
            elif op.tag in ("Reshape", "Output"):
                f = args[0]
            elif op.tag == "Einsum":
                matrix, vector = args
                if matrix.coords is not None and vector.coords is not None:
                    width = prod(plan[op.args[1]].shape)
                    if width:
                        columns = set(vector.coords)
                        f = _Fact(
                            coords=tuple(
                                index // width
                                for index in matrix.coords
                                if index % width in columns
                            )
                        )
            elif op.tag == "IfRegion":
                yes = yield op.branches[0].plan, tuple(args[1:]), optional
                no = yield op.branches[1].plan, tuple(args[1:]), optional
                selected = args[0].coords
                f = _Fact(
                    max(yes.length, no.length)
                    if yes.length is not None and no.length is not None
                    else None,
                    yes.coords
                    if selected == (0,)
                    else no.coords
                    if selected == (1,)
                    else None,
                )
            elif op.tag == "LambdaRegion":
                yield op.branches[0].plan, (*args, _Fact()), optional
            elif op.tag == "Unfold":
                count, initial = args
                body = op.branches[0]
                if op.ty == NAT:
                    if count.length is None or count.length == 1:
                        # Visit the graph even when the number of runtime
                        # invocations is unknown, to find closed subterms.
                        yield body.plan, (_Fact(),), optional
                    if count.length is not None:
                        state = initial
                        longest = state.length
                        chosen = state.coords if count.coords == (0,) else None
                        for k in range(1, count.length):
                            state = yield body.plan, (state,), optional
                            if state.length is None or longest is None:
                                longest = None
                            else:
                                longest = max(longest, state.length)
                            if count.coords == (k,):
                                chosen = state.coords
                        f = _Fact(longest, chosen)
                else:
                    # Shape of every finite state is independent of the count.
                    yield body.plan, (_Fact(),), optional
                    if (
                        op.buf
                        and count.coords is not None
                        and len(count.coords) == 1
                        and initial.coords is not None
                    ):
                        power = stored[op.buf]
                        k = count.coords[0]
                        if k >= power.shape[0]:
                            k = op.cycle + (k - op.cycle) % (power.shape[0] - op.cycle)
                        width = power.shape[1]
                        cols = set(initial.coords)
                        f = _Fact(
                            coords=tuple(
                                (ix // width) % width
                                for ix, _ in power.entries
                                if ix // (width * width) == k and ix % width in cols
                            )
                        )
                    elif (
                        not op.buf
                        and count.coords is not None
                        and len(count.coords) == 1
                        and initial.coords is not None
                    ):
                        f = initial
                        for _ in range(count.coords[0]):
                            f = yield body.plan, (f,), True
                            if f.coords is None:
                                break
            if f.coords is not None and len(set(f.coords)) != len(f.coords):
                # A repeated coefficient cannot be represented by a sparse
                # zero/one buffer. Preserve its exact run-time contraction.
                f = _Fact(f.length)
            if (
                can_fold
                and closed[-1]
                and op.ty != NAT
                and f.coords is not None
                and op.tag in ("IfRegion", "Unfold", "Einsum")
            ):
                folds[id(op)] = f.coords
            if f.length is not None and f.length > limit:
                raise RumError(
                    "R0404",
                    f"{op.tag} needs {f.length} Nat coordinates, budget {limit}",
                    hint="Raise max_nat_support or reduce the count.",
                )
            facts.append(f)
        return facts[-1]

    # Walk arbitrarily deep lexical regions without Python recursion.
    stack = [inspect(raw.plan, ())]
    result: _Fact | None = None
    while stack:
        run = stack[-1]
        try:
            task = next(run) if result is None else run.send(result)
        except StopIteration as end:
            result = end.value
            stack.pop()
        else:
            stack.append(inspect(*task))
            result = None
    if raw.output.ty == NAT and not raw.inputs:
        if raw.holes and (result is None or result.length is None):
            return raw
        if result is None or result.length is None:
            raise RumError("IE0001", "unknown support for a closed Nat result")
        raw = replace(raw, nat_output_support=result.length)
    if not folds:
        return raw
    # Prune only within the defining scope, remapping branch-local SSA
    # indices and results independently of the enclosing graph.
    rewritten: dict[int, tuple[Op, ...]] = {}
    for scope in reversed(scopes):
        live = {len(scope) - 1}
        for i in reversed(range(len(scope))):
            if i in live and id(scope[i]) not in folds:
                live.update(scope[i].args)
        remap: dict[int, int] = {}
        kept: list[Op] = []
        for i, original in enumerate(scope):
            if i not in live:
                continue
            remap[i] = len(kept)
            if id(original) in folds:
                name = f"folded_{len(stored)}"
                stored[name] = Buffer(
                    name,
                    original.shape,
                    tuple((j, 1) for j in sorted(folds[id(original)])),
                )
                kept.append(
                    Op("ConstTensor", (), original.shape, buf=name, ty=original.ty)
                )
            else:
                regions = tuple(
                    replace(
                        b,
                        plan=rewritten[id(b.plan)],
                        result=len(rewritten[id(b.plan)]) - 1,
                    )
                    for b in original.branches
                )
                kept.append(
                    replace(
                        original,
                        args=tuple(remap[j] for j in original.args),
                        branches=regions,
                    )
                )
        rewritten[id(scope)] = tuple(kept)
    out = rewritten[id(raw.plan)]
    active = list(out)
    names: set[str] = set()
    while active:
        q = active.pop()
        if q.buf:
            names.add(q.buf)
        active.extend(child for branch in q.branches for child in branch.plan)
    buffers = tuple(b for name, b in stored.items() if name in names)
    if sum(prod(b.shape) for b in buffers) > dense:
        return raw
    optimized = replace(raw, plan=tuple(out), buffers=buffers)
    optimized = replace(optimized, hash=blake3(canonical(optimized)).hexdigest())
    verify_lir(optimized)
    return optimized
