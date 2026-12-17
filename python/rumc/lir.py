"""Lower linear functions by connecting Boolean coordinates, not dense maps.

Each arrow has its result wires first, then argument wires. An application
plugs the argument into those trailing wires. A variable identifies two bundles
of wires. In this language there is no copying, so internal lambda application
eliminates itself during wiring without expanding the substituted source.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from math import prod
from string import ascii_letters

from blake3 import blake3

from .errors import RumError
from .frontend import (
    BOOL,
    NAT,
    HoleSpec,
    Node,
    Type,
    TypedProgram,
    valid_hole,
    verify_tir,
)

RUM_IR_VERSION = 1
_U64 = (1 << 64) - 1
Shape = tuple[int, ...]


def _fail(code: str, msg: str, hint: str) -> RumError:
    return RumError(code, msg, hint=hint)


def _width(ty: Type) -> int:
    work = [ty]
    width = 0
    while work:
        t = work.pop()
        if t.arg is None or t.result is None:
            width += 1
        else:
            work.extend((t.arg, t.result))
    return width


def dim(ty: Type) -> int:
    total = 1
    work = [ty]
    while work:
        t = work.pop()
        if t.arg is not None and t.result is not None:
            work.extend((t.arg, t.result))
        elif t.kind == "Nat":
            raise _fail(
                "R0403",
                f"{ty} has no finite materialized dimension",
                "Apply the function inside the program and keep Nat axes symbolic.",
            )
        else:
            total *= 2 if t.size is None else t.size
            if total > _U64:
                raise _fail(
                    "R0401", f"dimension for {ty} exceeds u64", "Factor the type."
                )
    return total


def shape(ty: Type) -> Shape:
    # The dynamic axis is resolved by its defining SSA operation, not a
    # globally shared unknown. Two different Nat inputs can differ in length.
    if ty.kind == "Nat":
        return (-1,)
    if ty.arg is not None and ty.result is not None:
        dim(ty)
        return dim(ty.result), dim(ty.arg)
    return (dim(ty),)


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
    # Derived by shape analysis for a closed Nat result. The symbolic LIR
    # and its content hash do not depend on this cached query.
    nat_output_support: int | None = None


def canonical(lay: Layout) -> bytes:
    def sig(slot: Slot) -> tuple[str, Shape]:
        return str(slot.ty), slot.shape

    def flat(op: Op) -> tuple[object, ...]:
        legacy = (op.tag, op.args, op.shape, op.slot, op.index, op.buf, op.spec)
        if op.tag == "Unfold":
            return (*legacy, str(op.ty), len(op.branches), op.cycle)
        if op.tag in ("ContractCaptured", "ContractFactors"):
            return (*legacy, str(op.ty), len(op.branches), op.rows, op.spine)
        if op.tag == "ContractStatic":
            return (*legacy, str(op.ty), len(op.branches), op.columns)
        return (
            legacy
            if op.ty is None and not op.branches
            else (*legacy, str(op.ty), len(op.branches))
        )

    def payload(row: object) -> bytes:
        return json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode("ascii")

    def nested(plan: tuple[Op, ...]) -> bytes:
        stream = bytearray()
        todo: list[Region | int] = [
            b for op in reversed(plan) for b in reversed(op.branches)
        ]
        while todo:
            branch = todo.pop()
            if isinstance(branch, int):
                stream[branch : branch + 8] = (len(stream) - branch - 8).to_bytes(
                    8, "little"
                )
                continue
            offset = len(stream)
            stream.extend(bytes(8))
            stream.extend(
                payload(
                    (
                        [sig(p) for p in branch.params],
                        [flat(q) for q in branch.plan],
                        branch.result,
                    )
                )
            )
            todo.append(offset)
            todo.extend(
                b for op in reversed(branch.plan) for b in reversed(op.branches)
            )
        return bytes(stream)

    fields = (
        [sig(s) for s in lay.inputs],
        sig(lay.output),
        [(b.name, b.shape, b.entries) for b in lay.buffers],
        [flat(op) for op in lay.plan],
        [(h.name, str(h.in_type), str(h.out_type)) for h in lay.holes],
    )
    return lay.version.to_bytes(4, "little") + payload(fields) + nested(lay.plan)


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise _fail("IE0001", msg, "Check the emitted tensor layout.")


def _verify_spec(spec: str, args: list[Shape], result: Shape) -> None:
    lhs, sep, rhs = spec.partition("->")
    terms = lhs.split(",")
    _check(
        bool(sep) and len(terms) == len(args) and len(args) in (1, 2), "einsum arity"
    )
    dims: dict[str, int] = {}
    counts: Counter[str] = Counter()
    for term, axes in zip(terms, args, strict=True):
        _check(term.startswith("...") and len(term) == 3 + len(axes), "einsum axes")
        for label, length in zip(term[3:], axes, strict=True):
            _check(
                label in ascii_letters and dims.setdefault(label, length) == length,
                "einsum contracted dimensions",
            )
            counts[label] += 1
    _check(rhs.startswith("...") and all(k in dims for k in rhs[3:]), "einsum output")
    _check(tuple(dims[c] for c in rhs[3:]) == result, "einsum result shape")
    counts.update(rhs[3:])
    _check(all(n == 2 for n in counts.values()), "unpaired tensor wires")


def _calls_hole(region: Region) -> bool:
    stack = [region]
    while stack:
        for op in stack.pop().plan:
            if op.tag == "Hole":
                return True
            stack.extend(op.branches)
    return False


def verify_lir(layout: Layout) -> None:
    _check(
        type(layout.version) is int and layout.version == RUM_IR_VERSION,
        "unknown layout",
    )
    declared: set[str] = set()
    for h in layout.holes:
        _check(
            valid_hole(h) and h.name not in declared,
            "invalid or duplicate hole signature",
        )
        declared.add(h.name)
        shape(h.in_type)
        shape(h.out_type)
    _check(
        all(s.shape == shape(s.ty) for s in (*layout.inputs, layout.output)),
        "incorrect signature",
    )
    _check(
        layout.output.ty.kind in ("Bool", "Vec", "Nat"), "expected fully applied output"
    )
    _check(bool(layout.plan) and layout.plan[-1].tag == "Output", "missing Output")
    data = {b.name: b for b in layout.buffers}
    _check(len(data) == len(layout.buffers), "duplicate buffer name")
    for b in data.values():
        _check(
            b.name.isidentifier()
            and 0 <= prod(b.shape) <= _U64
            and all(type(x) is int and 0 <= x <= _U64 for x in b.shape),
            "bad buffer metadata",
        )
        _check(
            all(
                type(i) is int and 0 <= i < prod(b.shape) and type(v) is int and v == 1
                for i, v in b.entries
            )
            and len({i for i, _ in b.entries}) == len(b.entries),
            "bad sparse entries",
        )
    used_buffers: set[str] = set()
    typed = any(op.ty is not None or op.branches for op in layout.plan)

    pending = [(layout.plan, layout.inputs, len(layout.plan) - 1, layout.output, False)]

    def scope(
        plan: tuple[Op, ...],
        params: tuple[Slot, ...],
        result: int,
        expected: Slot,
        *,
        local: bool,
    ) -> None:
        uses: Counter[int] = Counter()
        slots: list[int] = []
        _check(
            type(result) is int and result == len(plan) - 1 and result >= 0,
            "invalid result reference",
        )
        for i, op in enumerate(plan):
            _check(
                all(type(j) is int and 0 <= j < i for j in op.args),
                f"bad reference %{i}",
            )
            refs = [plan[j] for j in op.args]
            args = [r.shape for r in refs]
            uses.update(op.args)
            _check(
                (op.tag in ("Input", "Param", "Hole") or op.slot == -1)
                and (op.tag == "Basis" or op.index == -1)
                and (op.tag == "ContractStatic" or not op.columns)
                and type(op.spine) is int
                and (
                    op.tag in ("ContractCaptured", "ContractFactors")
                    or (not op.rows and op.spine == 0)
                )
                and (op.tag in ("ConstTensor", "Unfold") or op.buf == "")
                and type(op.cycle) is int
                and (op.tag == "Unfold" or op.cycle == -1)
                and (op.tag == "Einsum" or op.spec == "")
                and (
                    op.tag in ("IfRegion", "Unfold", "LambdaRegion") or not op.branches
                ),
                f"unexpected op metadata %{i}",
            )
            _check(
                (op.ty == NAT and op.shape == (-1,) and type(op.shape[0]) is int)
                or (
                    op.ty != NAT
                    and all(type(a) is int and 0 <= a <= _U64 for a in op.shape)
                    and prod(op.shape) <= _U64
                ),
                f"bad shape %{i}",
            )
            if op.tag in ("Input", "Param"):
                _check(
                    op.tag == ("Param" if local else "Input"),
                    "implicit module input or invalid parameter scope",
                )
                _check(
                    not args
                    and type(op.slot) is int
                    and 0 <= op.slot < len(params)
                    and op.shape == params[op.slot].shape
                    and (not typed or op.ty == params[op.slot].ty),
                    f"bad slot %{i}",
                )
                slots.append(op.slot)
            elif op.tag == "Hole":
                _check(
                    type(op.slot) is int and 0 <= op.slot < len(layout.holes),
                    f"bad hole index %{i}",
                )
                spec = layout.holes[op.slot]
                _check(
                    len(refs) == 1
                    and refs[0].ty == spec.in_type
                    and refs[0].shape == shape(spec.in_type)
                    and op.ty == spec.out_type
                    and op.shape == shape(spec.out_type),
                    f"bad hole signature for {spec.name} at %{i}",
                )
            elif op.tag == "Basis" and op.ty == NAT:
                _check(
                    not args and type(op.index) is int and 0 <= op.index < _U64,
                    "bad Nat basis",
                )
            elif op.tag == "Shift":
                _check(len(refs) == 1 and refs[0].ty == op.ty == NAT, "bad Nat shift")
            elif op.tag == "Add":
                _check(
                    len(refs) == 2
                    and refs[0].ty == refs[1].ty == op.ty == NAT
                    and op.args[0] != op.args[1],
                    "bad Nat add",
                )
            elif op.tag == "LambdaRegion":
                _check(
                    op.ty is not None
                    and op.ty.arg is not None
                    and op.ty.result is not None
                    and op.shape == shape(op.ty)
                    and len(op.branches) == 1
                    and len(set(op.args)) == len(op.args)
                    and (
                        any(ref.ty == NAT for ref in refs)
                        or _calls_hole(op.branches[0])
                    ),
                    "invalid function region",
                )
                assert (
                    op.ty is not None
                    and op.ty.arg is not None
                    and op.ty.result is not None
                )
                fn_body = op.branches[0]
                _check(
                    len(fn_body.params) == len(refs) + 1
                    and all(
                        s.ty == ref.ty and s.shape == ref.shape == shape(s.ty)
                        for s, ref in zip(fn_body.params[:-1], refs, strict=True)
                    )
                    and fn_body.params[-1].ty == op.ty.arg
                    and fn_body.params[-1].shape == shape(op.ty.arg),
                    "function region signature mismatch",
                )
                result_slot = Slot("result", op.ty.result, shape(op.ty.result))
                pending.append(
                    (fn_body.plan, fn_body.params, fn_body.result, result_slot, True)
                )
            elif op.tag == "Unfold":
                _check(
                    len(refs) == 2
                    and op.args[0] != op.args[1]
                    and refs[0].ty == NAT
                    and refs[1].ty == op.ty
                    and op.ty is not None
                    and refs[1].shape == op.shape == shape(op.ty)
                    and len(op.branches) == 1,
                    "invalid iteration",
                )
                assert op.ty is not None
                body = op.branches[0]
                _check(
                    len(body.params) == 1
                    and body.params[0].ty == op.ty
                    and body.params[0].shape == op.shape,
                    "invalid iteration parameter",
                )
                pending.append(
                    (body.plan, body.params, body.result, body.params[0], True)
                )
                if op.buf:
                    _check(
                        op.ty != NAT and op.buf in data and not _calls_hole(body),
                        "invalid iteration powers",
                    )
                    dims = data[op.buf].shape
                    _check(
                        len(dims) == 3
                        and dims[0] >= 1
                        and dims[1:] == (prod(op.shape),) * 2
                        and 0 <= op.cycle < dims[0],
                        "invalid power shapes",
                    )
                    used_buffers.add(op.buf)
                else:
                    _check(op.cycle == -1, "cycle without powers")
            elif op.tag == "Basis":
                _check(
                    not args
                    and op.shape == (2,)
                    and type(op.index) is int
                    and op.index in (0, 1)
                    and (not typed or op.ty == BOOL),
                    "bad Bool basis",
                )
            elif op.tag == "ConstTensor":
                _check(
                    not args and op.buf in data and data[op.buf].shape == op.shape,
                    "unknown constant",
                )
                used_buffers.add(op.buf)
            elif op.tag == "Reshape":
                _check(
                    len(args) == 1 and prod(args[0]) == prod(op.shape), "bad reshape"
                )
                _check(not typed or op.ty == refs[0].ty, "reshape changes type")
            elif op.tag == "ContractFactors":
                fn = refs[0].ty if refs else None
                _check(
                    typed
                    and fn is not None
                    and fn.arg is not None
                    and op.ty is not None
                    and 1 <= op.spine
                    and refs[0].shape == shape(fn)
                    and op.shape == shape(op.ty)
                    and len(set(op.args)) == len(op.args)
                    and all(
                        r.ty is not None and r.shape == shape(r.ty) for r in refs[1:]
                    ),
                    "invalid factored contraction",
                )
                assert fn is not None and fn.arg is not None
                dimensions: list[int] = []
                result_ty: Type | None = fn
                for _ in range(op.spine):
                    _check(
                        result_ty is not None
                        and result_ty.arg is not None
                        and result_ty.result is not None,
                        "invalid factored spine",
                    )
                    assert result_ty is not None and result_ty.arg is not None
                    dimensions.append(dim(result_ty.arg))
                    result_ty = result_ty.result
                _check(result_ty == op.ty, "invalid factored contraction result")
                widths = (
                    dimensions[0],
                    prod(dimensions[1:]),
                    *(prod(r.shape) for r in refs[1:]),
                )
                _check(
                    tuple(sorted(op.rows)) == op.rows
                    and all(
                        len(row) == len(widths)
                        and all(
                            type(j) is int and 0 <= j < d
                            for j, d in zip(row, widths, strict=True)
                        )
                        for row in op.rows
                    ),
                    "invalid factored contraction axes",
                )
            elif op.tag == "ContractCaptured":
                fn = refs[0].ty if refs else None
                _check(
                    typed
                    and fn is not None
                    and fn.arg is not None
                    and fn.arg.kind == "Fun"
                    and op.ty is not None
                    and 0 <= op.spine < len(refs)
                    and refs[0].shape == shape(fn)
                    and op.shape == shape(op.ty)
                    and all(
                        r.ty is not None and shape(r.ty) == r.shape for r in refs[1:]
                    ),
                    "invalid captured contraction",
                )
                assert fn is not None and fn.arg is not None
                result_ty = fn.result
                for operand in refs[len(refs) - op.spine :]:
                    _check(
                        result_ty is not None
                        and result_ty.arg == operand.ty
                        and result_ty.result is not None,
                        "invalid curried contraction operand",
                    )
                    assert result_ty is not None
                    result_ty = result_ty.result
                _check(result_ty == op.ty, "invalid curried contraction result")
                widths = (dim(fn.arg), *(prod(r.shape) for r in refs[1:]))
                _check(
                    tuple(sorted(op.rows)) == op.rows
                    and all(
                        len(row) == len(widths)
                        and all(
                            type(i) is int and 0 <= i < d
                            for i, d in zip(row, widths, strict=True)
                        )
                        for row in op.rows
                    ),
                    "invalid captured contraction axes",
                )
            elif op.tag == "ContractStatic":
                fn = refs[0].ty if len(refs) == 1 else None
                _check(
                    typed
                    and fn is not None
                    and fn.arg is not None
                    and fn.arg.kind == "Fun"
                    and op.ty is not None
                    and fn.result == op.ty
                    and refs[0].shape == shape(fn)
                    and op.shape == shape(op.ty)
                    and tuple(sorted(op.columns)) == op.columns
                    and all(
                        type(j) is int and 0 <= j < dim(fn.arg) for j in op.columns
                    ),
                    "invalid static contraction",
                )
            elif op.tag == "Einsum":
                _verify_spec(op.spec, args, op.shape)
                if typed:
                    _check(
                        len(refs) == 2
                        and refs[0].ty is not None
                        and refs[0].ty.kind == "Fun"
                        and refs[0].ty.arg == refs[1].ty
                        and refs[0].ty.result == op.ty,
                        "ill-typed contraction",
                    )
                    _check(op.spec == "...ij,...j->...i", "invalid application")
            elif op.tag == "IfRegion":
                _check(
                    bool(refs) and refs[0].ty == BOOL and args[0] == (2,),
                    "invalid If selector",
                )
                _check(len(set(op.args)) == len(op.args), "duplicate region operand")
                _check(
                    len(op.branches) == 2 and op.ty is not None,
                    "missing branch or output type",
                )
                assert op.ty is not None
                _check(op.shape == shape(op.ty), "invalid region result shape")
                for branch in op.branches:
                    _check(
                        len(branch.params) == len(refs) - 1
                        and all(
                            p.ty == r.ty and p.shape == r.shape == shape(p.ty)
                            for p, r in zip(branch.params, refs[1:], strict=True)
                        ),
                        "branch signature mismatch",
                    )
                    pending.append(
                        (
                            branch.plan,
                            branch.params,
                            branch.result,
                            Slot("result", op.ty, op.shape),
                            True,
                        )
                    )
            elif op.tag == "Output":
                _check(
                    not local
                    and i == result
                    and args == [expected.shape]
                    and op.shape == expected.shape
                    and (not typed or refs[0].ty == expected.ty),
                    "bad output",
                )
            else:
                _check(False, f"unknown op %{i}")
            if typed:
                _check(
                    op.ty is not None
                    and (op.ty == NAT or prod(op.shape) == dim(op.ty)),
                    "invalid typed shape",
                )
        _check(sorted(slots) == list(range(len(params))), "input coverage")
        _check(all(uses[i] == 1 for i in range(result)), "single use")
        _check(
            plan[result].shape == expected.shape
            and (not typed or plan[result].ty == expected.ty),
            "incompatible branch result",
        )

    while pending:
        plan, params, result, expected, local = pending.pop()
        scope(plan, params, result, expected, local=local)
    _check(used_buffers == set(data), "unused buffer")
    _check(
        blake3(canonical(layout)).hexdigest() == layout.hash, "content hash mismatch"
    )


def show(layout: Layout) -> str:
    lines = [f"rumc ir {layout.version} {layout.hash}"]
    for h in layout.holes:
        lines.append(f"extern {h.name} : {Type('Fun', h.in_type, h.out_type)}")

    tasks: list[tuple[str, int, Op] | str] = [
        ("", i, op) for i, op in reversed(list(enumerate(layout.plan)))
    ]
    while tasks:
        task = tasks.pop()
        if isinstance(task, str):
            lines.append(task)
            continue
        indent, i, op = task
        detail = {
            "Input": str(op.slot),
            "Param": str(op.slot),
            "Basis": str(op.index),
            "ConstTensor": op.buf,
            "Einsum": op.spec,
            "Unfold": f"powers={op.buf} cycle={op.cycle}" if op.buf else "",
        }.get(op.tag, "")
        if op.tag == "Hole":
            detail = layout.holes[op.slot].name
        refs = ", ".join(f"%{j}" for j in op.args)
        lines.append(f"{indent}%{i} = {op.tag}({refs}) {detail} : {op.shape}")
        labels = (
            ("step",)
            if op.tag == "Unfold"
            else ("column",)
            if op.tag == "LambdaRegion"
            else ("then", "else")
        )
        for label, graph in reversed(tuple(zip(labels, op.branches))):
            tasks.append(f"{indent}    yield %{graph.result}")
            tasks.extend(
                (indent + "    ", j, q)
                for j, q in reversed(list(enumerate(graph.plan)))
            )
            tasks.append(f"{indent}  {label}:")

    return "\n".join(lines)


def make_layout(
    program: TypedProgram,
    *,
    max_dense_elems: int = 1 << 24,
    max_nat_support: int = 4096,
    max_plan_ops: int = 1 << 20,
    slack: int = 0,
) -> Layout:
    verify_tir(program)
    if slack:
        raise _fail("R0501", "spare dimensions unavailable", "Use slack=0.")
    if min(max_nat_support, max_plan_ops, max_dense_elems) < 0:
        raise ValueError("budgets must be nonnegative")

    def region_layout() -> Layout:
        from ._nat import finish
        from ._regions import lower

        raw = lower(program, max_dense_elems, max_plan_ops, max_nat_support)
        return finish(raw, max_nat_support, max_dense_elems, max_plan_ops)

    if program.externs:
        from .normalize import expose_inputs

        program = expose_inputs(program)
        return region_layout()
    types = list(program.types)
    visited: set[Type] = set()
    while types:
        t = types.pop()
        if t in visited:
            continue
        visited.add(t)
        if t.kind in ("Vec", "Nat"):
            return region_layout()
        if t.arg is not None and t.result is not None:
            types.extend((t.arg, t.result))
    todo = [program.root]
    seen_nodes: set[int] = set()
    while todo:
        node = todo.pop()
        if id(node) in seen_nodes:
            continue
        seen_nodes.add(id(node))
        if node.kind in ("If", "Iter", "Zero", "Numeral", "Succ"):
            return region_layout()
        todo.extend(node.children)
    ops: list[Op] = []
    inputs: list[Slot] = []
    buffers: list[Buffer] = []
    parents: list[int] = []
    factors: list[tuple[int, tuple[int, ...]]] = []

    def budget(n: int) -> None:
        if n > max_plan_ops:
            raise RumError(
                "R0405",
                f"{program.name} needs at least {n} operations, budget {max_plan_ops}",
                program.root.span,
                "Pass a function input or raise max_plan_ops.",
            )

    def emit(op: Op) -> int:
        budget(len(ops) + 1)
        if (
            op.tag not in ("Input", "Output", "Reshape")
            and prod(op.shape) > max_dense_elems
        ):
            raise _fail(
                "R0402",
                f"{op.tag} {op.shape} needs {prod(op.shape)} elements, "
                f"budget {max_dense_elems}",
                "Raise max_dense_elems or factor the map.",
            )
        ops.append(op)
        return len(ops) - 1

    def fresh(n: int) -> tuple[int, ...]:
        first = len(parents)
        parents.extend(range(first, first + n))
        return tuple(range(first, first + n))

    def find(x: int) -> int:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def join(a: int, b: int) -> None:
        left, right = find(a), find(b)
        _check(left != right, "cyclic wire")
        parents[left] = right

    # Expose the full curried signature, including function-valued parameters.
    ty = program.ty
    surface = program.root
    bundles: list[tuple[int, ...]] = []
    while ty.arg is not None and ty.result is not None:
        slot = len(inputs)
        name = surface.name if surface.kind == "Fun" else None
        if surface.kind == "Fun":
            surface = surface.children[0]
        dims = shape(ty.arg)
        inputs.append(Slot(name or f"arg{slot}", ty.arg, dims))
        ref = emit(Op("Input", (), dims, slot=slot))
        bundle = fresh(_width(ty.arg))
        if dims != (2,) * len(bundle):
            ref = emit(Op("Reshape", (ref,), (2,) * len(bundle)))
        factors.append((ref, bundle))
        bundles.append(bundle)
        ty = ty.result
    result = fresh(1)
    ports = result + tuple(i for b in reversed(bundles) for i in b)
    env: dict[int, tuple[int, ...]] = {}
    tasks: list[tuple[Node, tuple[int, ...]]] = [(program.root, ports)]
    seen = 0
    while tasks:
        node, ports = tasks.pop()
        seen += 1
        budget(seen)
        if node.kind == "Fun":
            assert node.ty.arg is not None and node.binder is not None
            n = _width(node.ty.arg)
            env[node.binder] = ports[-n:]
            tasks.append((node.children[0], ports[:-n]))
        elif node.kind == "Var":
            assert node.binder is not None
            for a, b in zip(env[node.binder], ports, strict=True):
                join(a, b)
        elif node.kind == "App":
            fn, arg = node.children
            shared = fresh(_width(arg.ty))
            tasks.extend(((arg, shared), (fn, ports + shared)))
        else:
            index = 0 if node.kind == "True" else 1
            if not inputs:
                buffers.append(Buffer("literal", (2,), ((index, 1),)))
                ref = emit(Op("ConstTensor", (), (2,), buf="literal"))
            else:
                ref = emit(Op("Basis", (), (2,), index=index))
            factors.append((ref, ports))

    # Each internal edge occurs twice. Contract traces first, then join
    # neighboring factors, favoring the smallest available intermediate.
    def contract(
        items: list[tuple[int, tuple[int, ...]]],
    ) -> tuple[int, tuple[int, ...]]:
        counts = Counter(k for _, wires in items for k in wires)
        if len(counts) > len(ascii_letters):
            raise _fail(
                "R0402",
                f"{len(counts)} contraction labels exceed 52",
                "Factor the map into smaller functions.",
            )
        labels = dict(zip(counts, ascii_letters))
        out = tuple(k for k, count in counts.items() if count == 1)
        left = ",".join("..." + "".join(labels[k] for k in ws) for _, ws in items)
        spec = left + "->..." + "".join(labels[k] for k in out)
        return emit(
            Op("Einsum", tuple(i for i, _ in items), (2,) * len(out), spec=spec)
        ), out

    active: dict[int, tuple[int, ...]] = {}
    for ref, ports in factors:
        wires = tuple(find(p) for p in ports)
        if len(wires) != len(set(wires)):
            ref, wires = contract([(ref, wires)])
        active[ref] = wires
    while len(active) > 1:
        edges: dict[int, int] = {}
        pairs: Counter[tuple[int, int]] = Counter()
        for ref, wires in active.items():
            for key in wires:
                if key in edges:
                    pairs[edges[key], ref] += 1
                else:
                    edges[key] = ref
        _check(bool(pairs), "disconnected tensor graph")

        def cost(pair: tuple[int, int], pairs: Counter[tuple[int, int]] = pairs) -> int:
            return len(active[pair[0]]) + len(active[pair[1]]) - 2 * pairs[pair]

        pair = min(pairs, key=cost)
        ref, wires = contract([(i, active.pop(i)) for i in pair])
        active[ref] = wires
    ref, wires = next(iter(active.items()))
    _check(wires == (find(result[0]),), "unexpected free axes")
    emit(Op("Output", (ref,), (2,)))
    raw = Layout(
        RUM_IR_VERSION,
        tuple(inputs),
        Slot("result", BOOL, (2,)),
        tuple(buffers),
        tuple(ops),
        (),
        "",
    )
    layout = replace(raw, hash=blake3(canonical(raw)).hexdigest())
    verify_lir(layout)
    return layout
