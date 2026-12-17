"""Capture-free beta reduction and selective commuting on a shared typed DAG."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import RumError
from .frontend import (
    BOOL,
    NAT,
    IrViolation,
    Node,
    Type,
    TypedProgram,
    verify_tir,
    verify_tir_fragment,
)

# The binding tuple is restricted to the current node's free variables. Keeping
# unrelated bindings would destroy sharing after two nested conditionals.
_Env = tuple[tuple[int, Node], ...]
_Key = tuple[int, tuple[tuple[int, int], ...]]


@dataclass(frozen=True, slots=True)
class _Visit:
    node: Node
    env: _Env


@dataclass(frozen=True, slots=True)
class _Assemble:
    node: Node
    binder: int | None


@dataclass(frozen=True, slots=True)
class _Apply:
    site: Node
    fn: Node
    arg: Node


@dataclass(frozen=True, slots=True)
class _Join:
    site: Node
    selector: Node


@dataclass(frozen=True, slots=True)
class _Remember:
    key: _Key


@dataclass(frozen=True, slots=True)
class _RememberApp:
    key: tuple[int, int, int]
    site: Node
    fn: Node
    arg: Node
    rewritten: bool


_Task = _Visit | _Assemble | _Apply | _Join | _Remember | _RememberApp


def _too_large(ty: Type, limit: int) -> bool:
    # Saturate the product rather than materializing very large dimensions.
    # A Vec[0] factor makes the whole finite space zero-dimensional.
    pending = [ty]
    size = 1
    while pending:
        current = pending.pop()
        if current == NAT:
            return True
        if current.arg is not None and current.result is not None:
            pending.extend((current.arg, current.result))
        else:
            size = min(limit + 1, size * (2 if current.size is None else current.size))
    return size > limit


def normalize(
    program: TypedProgram,
    *,
    max_plan_ops: int = 1 << 20,
    max_dense_elems: int = 1 << 24,
) -> TypedProgram:
    """Normalize without expanding shared arguments into trees.

    The work budget counts distinct generated nodes and distinct contracted
    applications; lowering independently checks the final recursive plan.
    """
    if min(max_plan_ops, max_dense_elems) < 0:
        raise ValueError("budgets must be nonnegative")
    verify_tir(program)
    nodes: dict[int, Node] = {}
    names: dict[int, str] = {}
    binder_types: dict[int, Type] = {}
    shared: set[int] = set()
    reserved = {spec.name for spec in program.externs}
    pending = [program.root]
    while pending:
        node = pending.pop()
        if node.id in nodes:
            continue
        nodes[node.id] = node
        pending.extend(reversed(node.children))
        if node.kind in ("Fun", "Iter") and node.binder is not None and node.name:
            names[node.binder] = node.name
            param_ty = node.ty.arg if node.kind == "Fun" else node.ty
            assert param_ty is not None
            binder_types[node.binder] = param_ty
            reserved.add(node.name)

    def new_name(binder: int) -> str:
        name = f"_rum{binder}"
        while name in reserved:
            name += "_"
        reserved.add(name)
        return name

    # Lexical peers may originally use the same spelling. A beta step can
    # move one underneath the other, so avoid reintroducing shadowing.
    assigned: set[str] = set()
    for binder, name in names.items():
        if name in assigned:
            names[binder] = new_name(binder)
        assigned.add(names[binder])

    fresh = max(names, default=-1) + 1
    original_limit = max(nodes)
    next_id = original_limit + 1
    work = 0
    arena: dict[tuple[str, Type, int | None, tuple[int, ...], int | None], Node] = {}
    contexts = {c: c for c in program.contexts}
    memo: dict[_Key, Node] = {}
    reductions: dict[tuple[int, int, int], Node] = {}
    growth: dict[int, int] = {}
    sites: dict[int, Node] = {}
    opaque: set[int] = set()

    def spend(site: Node) -> None:
        nonlocal work
        work += 1
        growth[site.id] = growth.get(site.id, 0) + 1
        sites[site.id] = site
        if work > max_plan_ops:
            largest = sites[max(growth, key=growth.__getitem__)]
            raise RumError(
                "R0405",
                f"{program.name}: normalization needs at least {work} ops, "
                f"budget {max_plan_ops}; most growth at {largest.kind} node {largest.id}",
                largest.span,
                "Pass the function as an input or raise max_plan_ops.",
            )

    def emit(
        site: Node,
        kind: str,
        ty: Type,
        children: tuple[Node, ...] = (),
        binder: int | None = None,
    ) -> Node:
        nonlocal next_id
        # Only aliases with the same source provenance may merge into a
        # shared computed argument; matching independent closed expressions
        # are not evidence of duplication introduced by normalization.
        key = (
            kind,
            ty,
            binder,
            tuple(child.id for child in children),
            site.id
            if kind in ("App", "If", "Succ", "Iter", "Numeral", "Extern")
            else None,
        )
        if key in arena:
            return arena[key]
        spend(site)
        if kind == "Var" and binder is not None:
            ctx = (binder,)
        elif kind == "Fun" and binder is not None:
            body = children[0]
            if binder not in body.ctx or ty.result != body.ty:
                raise IrViolation(site, "invalid normalized binder")
            ctx = tuple(k for k in body.ctx if k != binder)
        elif kind == "Succ":
            ctx = children[0].ctx
        elif kind == "Iter":
            count, base, step = children
            if (
                binder is None
                or step.ctx != (binder,)
                or not set(count.ctx).isdisjoint(base.ctx)
            ):
                raise IrViolation(site, "invalid normalized iteration")
            ctx = tuple(sorted((*count.ctx, *base.ctx)))
        elif kind in ("App", "If"):
            left, right = children[:2]
            if kind == "If":
                other = children[2]
                if (
                    left.ty != BOOL
                    or right.ty != ty
                    or other.ty != ty
                    or right.ctx != other.ctx
                ):
                    raise IrViolation(site, "invalid normalized conditional")
            elif left.ty.arg != right.ty or left.ty.result != ty:
                raise IrViolation(site, "invalid normalized application")
            if not set(left.ctx).isdisjoint(right.ctx):
                raise IrViolation(site, "normalization would duplicate a binder")
            ctx = tuple(sorted((*left.ctx, *right.ctx)))
        else:
            ctx = ()
        result = Node(
            next_id,
            kind,
            ty,
            contexts.setdefault(ctx, ctx),
            site.span,
            binder,
            names[binder]
            if binder is not None
            else site.name
            if kind in ("Numeral", "Extern")
            else None,
            children,
        )
        next_id += 1
        if kind == "Extern" or any(child.id in opaque for child in children):
            opaque.add(result.id)
        arena[key] = result
        memo[(result.id, ())] = result
        return result

    tasks: list[_Task] = [_Visit(program.root, ())]
    values: list[Node] = []
    while tasks:
        task = tasks.pop()
        if isinstance(task, _Visit):
            n = task.node
            env = tuple((b, v) for b, v in task.env if b in n.ctx)
            key: _Key = (n.id, tuple((b, v.id) for b, v in env))
            if key in memo:
                values.append(memo[key])
                continue
            tasks.append(_Remember(key))
            if n.kind == "Var" and env:
                values.append(env[0][1])
                continue
            binder = n.binder
            if n.kind in ("Fun", "Iter") and env:
                # Different substitutions can leave two variants of the same
                # closure reachable. Each must have a unique lexical binder.
                param_ty = n.ty.arg if n.kind == "Fun" else n.ty
                if binder is None or param_ty is None:
                    raise IrViolation(n, "missing binder")
                names[fresh] = new_name(fresh)
                binder_types[fresh] = param_ty
                param = emit(n, "Var", param_ty, binder=fresh)
                env = (*env, (binder, param))
                binder = fresh
                fresh += 1
            tasks.append(_Assemble(n, binder))
            tasks.extend(_Visit(c, env) for c in reversed(n.children))
        elif isinstance(task, _Assemble):
            n = task.node
            count = len(n.children)
            start = len(values) - count
            args = tuple(values[start:])
            del values[start:]
            if n.kind == "App":
                fn, arg = args
                tasks.append(_Apply(n, fn, arg))
            else:
                values.append(emit(n, n.kind, n.ty, args, task.binder))
        elif isinstance(task, _Apply):
            fn, arg, site = task.fn, task.arg, task.site
            pair = (fn.id, arg.id, site.id)
            if pair in reductions:
                values.append(reductions[pair])
                continue
            beta = fn.kind == "Fun" and fn.binder is not None
            # A branch may be nonlinear. Apply it to the argument before
            # combining the outputs rather than sampling its basis columns.
            commute = fn.kind == "If" and (
                fn.id in opaque or _too_large(fn.ty, max_dense_elems)
            )
            tasks.append(_RememberApp(pair, site, fn, arg, beta or commute))
            if (
                (beta or commute)
                and arg.kind in ("App", "If", "Succ", "Iter")
                and arg.ty.kind != "Fun"
            ):
                shared.add(arg.id)
            if fn.kind == "Fun" and fn.binder is not None:
                spend(site)
                tasks.append(_Visit(fn.children[0], ((fn.binder, arg),)))
            elif commute:
                spend(site)
                selector, yes, no = fn.children
                tasks.extend(
                    (
                        _Join(site, selector),
                        _Apply(site, no, arg),
                        _Apply(site, yes, arg),
                    )
                )
            else:
                values.append(emit(site, "App", site.ty, (fn, arg)))
        elif isinstance(task, _Join):
            no, yes = values.pop(), values.pop()
            values.append(emit(task.site, "If", task.site.ty, (task.selector, yes, no)))
        elif isinstance(task, _Remember):
            memo[task.key] = values[-1]
        else:
            rewritten = values[-1]
            if task.rewritten:
                expected = tuple(sorted((*task.fn.ctx, *task.arg.ctx)))
                bindings = {b: (names[b], binder_types[b]) for b in expected}
                verify_tir_fragment(
                    program, rewritten, task.site.ty, expected, bindings
                )
            reductions[task.key] = rewritten

    (root,) = values
    if root.ty != program.root.ty or root.ctx != program.root.ctx:
        raise IrViolation(root, "normalization changed the root judgment")
    reachable: set[int] = set()
    todo = [root]
    while todo:
        node = todo.pop()
        if node.id not in reachable:
            reachable.add(node.id)
            todo.extend(node.children)
    result = replace(
        program,
        root=root,
        contexts=tuple(contexts),
        shared=frozenset(shared & reachable),
    )
    verify_tir(result)
    return result


def expose_inputs(program: TypedProgram) -> TypedProgram:
    """Make implicit curried inputs explicit before analyzing opaque calls.

    A result such as `if b then f else g` may select nonlinear functions.
    Give each branch the actual argument rather than first converting those
    functions to a matrix of basis outputs.
    """
    prefix: list[Node] = []
    tail = program.root
    while tail.kind == "Fun":
        prefix.append(tail)
        tail = tail.children[0]
    if tail.ty.kind != "Fun":
        return program
    nodes: set[int] = set()
    names = {h.name for h in program.externs}
    binder = 0
    todo = [program.root]
    while todo:
        node = todo.pop()
        if node.id in nodes:
            continue
        nodes.add(node.id)
        if node.binder is not None:
            binder = max(binder, node.binder + 1)
        if node.name:
            names.add(node.name)
        todo.extend(node.children)
    index = max(nodes) + 1
    params: list[tuple[Type, int, str]] = []
    current = tail
    while current.ty.arg is not None and current.ty.result is not None:
        name = f"arg{len(prefix) + len(params)}"
        while name in names:
            name += "_"
        names.add(name)
        params.append((current.ty, binder, name))
        arg = Node(index, "Var", current.ty.arg, (binder,), tail.span, binder, name)
        current = Node(
            index + 1,
            "App",
            current.ty.result,
            (*current.ctx, binder),
            tail.span,
            children=(current, arg),
        )
        index += 2
        binder += 1
    for ty, slot, name in reversed(params):
        current = Node(
            index, "Fun", ty, current.ctx[:-1], tail.span, slot, name, (current,)
        )
        index += 1
    for parent in reversed(prefix):
        current = replace(parent, children=(current,))
    result = replace(program, root=current)
    verify_tir(result)
    return result


def multilinear_slots(program: TypedProgram) -> tuple[int, ...]:
    """Return input indices that never flow through an external argument.

    This is a structural condition, independent of the bound modules. A
    linear module may preserve linearity in more slots than this analysis
    guarantees. Programs with externs are beyond the papers' theorems.
    """
    verify_tir(program)
    if not program.externs:
        ty = program.ty
        width = 0
        while ty.result is not None:
            width += 1
            ty = ty.result
        return tuple(range(width))
    body = normalize(expose_inputs(program)).root
    inputs: list[int] = []
    while body.kind == "Fun":
        assert body.binder is not None
        inputs.append(body.binder)
        body = body.children[0]

    # The state reads the base, not the count. Repeated applications can
    # therefore feed base dependencies through a hole in a nested body.
    origins: dict[int, tuple[int, ...]] = {}
    pending: list[int] = []
    seen: set[int] = set()
    stack = [body]
    while stack:
        node = stack.pop()
        if node.id in seen:
            continue
        seen.add(node.id)
        if node.kind == "Iter":
            assert node.binder is not None
            origins[node.binder] = node.children[1].ctx
        if node.kind == "App" and node.children[0].kind == "Extern":
            pending.extend(node.children[1].ctx)
        stack.extend(node.children)
    exempt: set[int] = set()
    while pending:
        key = pending.pop()
        if key not in exempt:
            exempt.add(key)
            pending.extend(origins.get(key, ()))
    return tuple(i for i, key in enumerate(inputs) if key not in exempt)
