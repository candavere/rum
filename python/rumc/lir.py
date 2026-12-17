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
from .frontend import BOOL, Node, Type, TypedProgram, verify_tir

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
    n = _width(ty)
    if n >= 64:
        raise _fail(
            "R0401", f"dimension 2^{n} for {ty} exceeds u64", "Factor the type."
        )
    return 1 << n


def shape(ty: Type) -> Shape:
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


@dataclass(frozen=True)
class Layout:
    version: int
    inputs: tuple[Slot, ...]
    output: Slot
    buffers: tuple[Buffer, ...]
    plan: tuple[Op, ...]
    holes: tuple[str, ...]
    hash: str


def canonical(lay: Layout) -> bytes:
    def sig(slot: Slot) -> tuple[str, Shape]:
        return str(slot.ty), slot.shape

    fields = (
        [sig(s) for s in lay.inputs],
        sig(lay.output),
        [(b.name, b.shape, b.entries) for b in lay.buffers],
        [
            (op.tag, op.args, op.shape, op.slot, op.index, op.buf, op.spec)
            for op in lay.plan
        ],
        lay.holes,
    )
    return lay.version.to_bytes(4, "little") + json.dumps(
        fields,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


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


def verify_lir(layout: Layout) -> None:
    _check(
        type(layout.version) is int
        and layout.version == RUM_IR_VERSION
        and not layout.holes,
        "unknown layout",
    )
    _check(
        all(s.shape == shape(s.ty) for s in (*layout.inputs, layout.output)),
        "incorrect signature",
    )
    _check(layout.output.ty == BOOL, "expected fully applied output")
    _check(bool(layout.plan) and layout.plan[-1].tag == "Output", "missing Output")
    data = {b.name: b for b in layout.buffers}
    _check(len(data) == len(layout.buffers), "duplicate buffer name")
    for b in data.values():
        _check(
            b.name.isidentifier()
            and 0 < prod(b.shape) <= _U64
            and all(type(x) is int and x > 0 for x in b.shape),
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
    uses: Counter[int] = Counter()
    slots: list[int] = []
    used_buffers: set[str] = set()
    for i, op in enumerate(layout.plan):
        _check(
            all(type(j) is int and 0 <= j < i for j in op.args), f"bad reference %{i}"
        )
        args = [layout.plan[j].shape for j in op.args]
        uses.update(op.args)
        _check(
            (op.tag == "Input" or op.slot == -1)
            and (op.tag == "Basis" or op.index == -1)
            and (op.tag == "ConstTensor" or op.buf == "")
            and (op.tag == "Einsum" or op.spec == ""),
            f"unexpected op metadata %{i}",
        )
        _check(
            all(type(a) is int and a > 0 for a in op.shape) and prod(op.shape) <= _U64,
            f"bad shape %{i}",
        )
        if op.tag == "Input":
            _check(
                not args
                and type(op.slot) is int
                and 0 <= op.slot < len(layout.inputs)
                and op.shape == layout.inputs[op.slot].shape,
                f"bad slot %{i}",
            )
            slots.append(op.slot)
        elif op.tag == "Basis":
            _check(
                not args
                and op.shape == (2,)
                and type(op.index) is int
                and op.index in (0, 1),
                "bad Bool basis",
            )
        elif op.tag == "ConstTensor":
            _check(
                not args and op.buf in data and data[op.buf].shape == op.shape,
                "unknown constant",
            )
            used_buffers.add(op.buf)
        elif op.tag == "Reshape":
            _check(len(args) == 1 and prod(args[0]) == prod(op.shape), "bad reshape")
        elif op.tag == "Einsum":
            _verify_spec(op.spec, args, op.shape)
        elif op.tag == "Output":
            _check(
                i == len(layout.plan) - 1
                and args == [layout.output.shape]
                and op.shape == layout.output.shape,
                "bad output",
            )
        else:
            _check(False, f"unknown op %{i}")
    _check(sorted(slots) == list(range(len(layout.inputs))), "input coverage")
    _check(used_buffers == set(data), "unused buffer")
    _check(all(uses[i] == 1 for i in range(len(layout.plan) - 1)), "single use")
    _check(
        blake3(canonical(layout)).hexdigest() == layout.hash, "content hash mismatch"
    )


def show(layout: Layout) -> str:
    lines = [f"rumc ir {layout.version} {layout.hash}"]
    for i, op in enumerate(layout.plan):
        detail = {
            "Input": str(op.slot),
            "Basis": str(op.index),
            "ConstTensor": op.buf,
            "Einsum": op.spec,
        }.get(op.tag, "")
        refs = ", ".join(f"%{j}" for j in op.args)
        lines.append(f"%{i} = {op.tag}({refs}) {detail} : {op.shape}")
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
