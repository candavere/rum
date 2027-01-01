"""Materialize verified, topologically ordered layouts directly on the target."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import prod
from typing import NamedTuple

import torch
from torch import Tensor, nn

from ._store import BufferKey, BufferStore
from .errors import RumDeviceError, RumLinkError, RumShapeError
from .lir import Buffer, Layout, Op

Device = str | torch.device
_CPU = (torch.float32, torch.float64)
_CUDA = (*_CPU, torch.float16, torch.bfloat16)


def device_mismatch(name: str, expected: Tensor, actual: Tensor) -> RumDeviceError:
    message = (
        f"{name} expected {expected.device} {expected.dtype}, "
        f"found {actual.device} {actual.dtype}"
    )
    if actual.device.type not in ("cpu", "cuda"):
        message += "; supported devices: (cpu, cuda)"
    return RumDeviceError(message)


def validate_pair(device: torch.device, dtype: torch.dtype) -> None:
    if device.type not in ("cpu", "cuda"):
        raise RumDeviceError(
            f"unsupported device {device}; supported devices: (cpu, cuda)",
            "Use a device in (cpu, cuda) with CPU float32/float64 or CUDA float16/bfloat16/float32/float64.",
        )
    if not (
        (device.type == "cpu" and dtype in _CPU)
        or (device.type == "cuda" and dtype in _CUDA)
    ):
        raise RumDeviceError(
            f"unsupported target {device}, {dtype}; supported devices: (cpu, cuda)",
            "Use CPU float32/float64 or CUDA float16/bfloat16/float32/float64.",
        )


def target(device: Device, dtype: torch.dtype) -> Tensor:
    """Also records device and dtype in modules with no constant buffers."""
    try:
        dev = torch.device(device)
        validate_pair(dev, dtype)
        return torch.empty(0, device=dev, dtype=dtype)
    except (AssertionError, TypeError, ValueError, RuntimeError) as exc:
        raise RumDeviceError(
            f"cannot allocate on {device}, {dtype}: {exc}; supported devices: (cpu, cuda)"
        ) from exc


@dataclass(frozen=True)
class Plan:
    ops: tuple[Op, ...]
    constants: dict[str, Tensor]
    anchor: Tensor


def _constant(buf: Buffer, anchor: Tensor) -> Tensor:
    flat = anchor.new_zeros(prod(buf.shape))
    if buf.entries:
        indices, values = zip(*buf.entries, strict=True)
        i = torch.tensor(indices, dtype=torch.long, device=anchor.device)
        flat.index_copy_(0, i, anchor.new_tensor(values))
    return flat.reshape(buf.shape)


def _schedule(ops: tuple[Op, ...]) -> tuple[Op, ...]:
    # Child tapes are needed only for non-inlined regions. Visit each
    # lexical plan once to find them, then schedule from the leaves up.
    pending = [ops]
    bodies: list[Op] = []
    compiled: dict[int, tuple[Op, ...]] = {}
    while pending:
        for node in pending.pop():
            if node.tag in ("Unfold", "LambdaRegion"):
                bodies.append(node)
            pending.extend(branch.plan for branch in node.branches)
    for node in reversed(bodies):
        body = node.branches[0]
        scheduled = _flatten(body.plan, compiled)
        compiled[id(node)] = (
            *scheduled,
            Op("Output", (len(scheduled) - 1,), scheduled[-1].shape),
        )
    return _flatten(ops, compiled)


class _MixBranches(NamedTuple):
    shape: tuple[int, ...]
    indices: list[int]
    selector: int
    yes: list[int]
    no: list[int]


def _flatten(
    ops: tuple[Op, ...], compiled: dict[int, tuple[Op, ...]]
) -> tuple[Op, ...]:
    # Translate verified lexical references to a flat, statically ordered tape.
    flat: list[Op] = []
    refs: list[int] = []
    work: list[tuple[Op, list[int], tuple[int, ...]] | _MixBranches] = [
        (op, refs, ()) for op in reversed(ops)
    ]
    while work:
        task = work.pop()
        if isinstance(task, _MixBranches):
            lowered = Op(
                "MixNat" if task.shape == (-1,) else "Mix",
                (task.selector, task.yes[-1], task.no[-1]),
                task.shape,
            )
            indices = task.indices
        else:
            op, indices, params = task
            if op.tag == "Param" and params:
                indices.append(params[op.slot])
                continue
            if op.tag in ("Unfold", "LambdaRegion"):
                body = op.branches[0]
                tape = compiled[id(op)]
                op = replace(
                    op, branches=(replace(body, plan=tape, result=len(tape) - 1),)
                )
            if op.tag == "IfRegion":
                captures = tuple(indices[j] for j in op.args[1:])
                yes, no = op.branches
                yes_refs: list[int] = []
                no_refs: list[int] = []
                work.append(
                    _MixBranches(
                        op.shape, indices, indices[op.args[0]], yes_refs, no_refs
                    )
                )
                work.extend((q, no_refs, captures) for q in reversed(no.plan))
                work.extend((q, yes_refs, captures) for q in reversed(yes.plan))
                continue
            lowered = replace(op, args=tuple(indices[j] for j in op.args))
        indices.append(len(flat))
        flat.append(lowered)
    return tuple(flat)


def materialize(
    layout: Layout,
    *,
    device: Device,
    dtype: torch.dtype,
    store: BufferStore,
    reserve: Callable[[BufferKey], None] | None = None,
) -> Plan:
    anchor = target(device, dtype)
    constants: dict[str, Tensor] = {}
    for buf in layout.buffers:
        key = (layout.hash, buf.name, anchor.device, dtype)
        constants[buf.name] = store.acquire(key, lambda b=buf: _constant(b, anchor))
        if reserve is not None:
            reserve(key)
    return Plan(_schedule(layout.plan), constants, anchor)


def _padded_sum(a: Tensor, b: Tensor) -> Tensor:
    common = max(a.shape[-1], b.shape[-1])
    return torch.nn.functional.pad(
        a, (0, common - a.shape[-1])
    ) + torch.nn.functional.pad(b, (0, common - b.shape[-1]))


def _power_sum(
    op: Op,
    count: Tensor,
    state: Tensor,
    constants: dict[str, Tensor],
    batch: tuple[int, ...],
) -> Tensor:
    size = count.shape[-1]
    # For finite maps with a repeated power, collect the weights of
    # identical powers. The prefix preceding the cycle is not repeated.
    powers = constants[op.buf]
    period = powers.shape[0] - op.cycle
    weights = torch.stack(
        [
            count[..., j]
            if j < op.cycle and j < size
            else count[..., j : j + 1].sum(-1)
            if j < op.cycle
            else count[..., j::period].sum(-1)
            for j in range(powers.shape[0])
        ],
        dim=-1,
    )
    flat = state.flatten(start_dim=len(batch))
    states = torch.einsum("kij,...j->...ki", powers, flat)
    return torch.einsum("...k,...ki->...i", weights, states).reshape(batch + op.shape)


class Binding(NamedTuple):
    name: str
    module: nn.Module
    normalize: bool


def check_hole_output(
    name: str, expected: Tensor, out: object, n: int, width: int | None, limit: int
) -> Tensor:
    if not isinstance(out, Tensor) or out.ndim != 2 or out.shape[0] != n:
        found = tuple(out.shape) if isinstance(out, Tensor) else type(out).__name__
        raise RumLinkError(
            f"hole {name} expected batch {n} and one feature axis, found {found}"
        )
    if out.device != expected.device or out.dtype != expected.dtype:
        raise device_mismatch(f"hole {name}", expected, out)
    if width is None:
        if not 1 <= out.shape[-1] <= limit:
            raise RumShapeError(
                f"hole {name} expected Nat support 1..{limit}, found {out.shape[-1]}"
            )
    elif out.shape[-1] != width:
        raise RumLinkError(
            f"hole {name} expected {(n, width)}, found {tuple(out.shape)}"
        )
    if out.layout != torch.strided:
        raise RumLinkError(
            f"hole {name} expected a strided tensor, found {out.layout}"
        )
    return out


def _invoke(
    binding: Binding,
    arg: Tensor,
    shape: tuple[int, ...],
    batch: tuple[int, ...],
    limit: int,
) -> Tensor:
    # Even unbatched calls have a batch of one at the module boundary.
    # Do not expose compiled buffers or another region's inputs to in-place ops.
    n = batch[0] if batch else 1
    x = arg.flatten(start_dim=len(batch))
    if not batch:
        x = x.unsqueeze(0)
    out = binding.module(x.clone())
    out = check_hole_output(
        binding.name, x, out, n, None if shape == (-1,) else prod(shape), limit
    )
    if binding.normalize:
        out = torch.softmax(out, dim=-1)
    return out.reshape(batch + ((out.shape[-1],) if shape == (-1,) else shape))


def execute(
    ops: tuple[Op, ...],
    inputs: tuple[Tensor, ...],
    constants: dict[str, Tensor],
    anchor: Tensor,
    batch: tuple[int, ...],
    limit: int = 4096,
    holes: tuple[Binding, ...] = (),
) -> Tensor:
    """Run the linear fragment. No data-dependent host decisions."""
    values: list[Tensor] = []
    # A shape-driven interpreter stack avoids host recursion even for
    # deeply nested iteration bodies. Each frame retains its own SSA table.
    frames: list[
        tuple[tuple[Op, ...], tuple[Tensor, ...], list[Tensor], int, int, Tensor]
    ] = []
    pc = 0
    state: Tensor
    result: Tensor
    while pc < len(ops):
        op = ops[pc]
        pc += 1
        if op.tag == "Output" and frames:
            state = values[op.args[0]]
            ops, inputs, values, pc, k, total = frames.pop()
            loop = ops[pc - 1]
            count = values[loop.args[0]]
            axes = batch + (1,) * len(loop.shape)
            term = count[..., k].reshape(axes) * state
            total = _padded_sum(total, term) if loop.shape == (-1,) else total + term
            if k + 1 < count.shape[-1]:
                frames.append((ops, inputs, values, pc, k + 1, total))
                ops = loop.branches[0].plan
                inputs = (state,)
                values = []
                pc = 0
                continue
            result = total
        elif op.tag in ("Input", "Param"):
            result = inputs[op.slot]
        elif op.tag == "Basis" and op.shape == (-1,):
            if op.index >= limit:
                raise RumShapeError(
                    f"Nat basis {op.index} exceeds support budget {limit}"
                )
            indices = torch.arange(op.index + 1, device=anchor.device)
            result = (
                (indices == op.index).to(anchor.dtype).expand(batch + (op.index + 1,))
            )
        elif op.tag == "Hole":
            result = _invoke(holes[op.slot], values[op.args[0]], op.shape, batch, limit)
        elif op.tag == "Shift":
            operand = values[op.args[0]]
            if operand.shape[-1] >= limit:
                raise RumShapeError(
                    f"succ needs Nat support {operand.shape[-1] + 1}, budget {limit}",
                    "Raise max_nat_support or reduce the input length.",
                )
            result = torch.nn.functional.pad(operand, (1, 0))
        elif op.tag == "Add":
            result = _padded_sum(values[op.args[0]], values[op.args[1]])
        elif op.tag == "MixNat":
            a, b, c = op.args
            result = _padded_sum(
                values[a][..., 0:1] * values[b], values[a][..., 1:2] * values[c]
            )
        elif op.tag == "LambdaRegion":
            graph = op.branches[0]
            outer = tuple(values[j] for j in op.args)
            domain = graph.params[-1].shape
            width = op.shape[1]
            if prod(op.shape) == 0:
                result = anchor.new_empty(batch + op.shape)
                for capture in outer:
                    result = result + capture.flatten(start_dim=len(batch))[
                        ..., :0
                    ].sum(-1).reshape(batch + (1, 1))
            else:
                basis_axis = torch.arange(width, device=anchor.device)
                columns: list[Tensor] = []
                for col in range(width):
                    arg = (
                        (basis_axis == col)
                        .to(anchor.dtype)
                        .reshape(domain)
                        .expand(batch + domain)
                    )
                    column = execute(
                        graph.plan,
                        (*outer, arg),
                        constants,
                        anchor,
                        batch,
                        limit,
                        holes,
                    )
                    columns.append(column.flatten(start_dim=len(batch)))
                result = torch.stack(columns, dim=-1)
        elif op.tag == "Unfold":
            count = values[op.args[0]]
            state = values[op.args[1]]
            if op.buf:
                result = _power_sum(op, count, state, constants, batch)
            else:
                axes = batch + (1,) * len(op.shape)
                total = count[..., 0].reshape(axes) * state
                if count.shape[-1] > 1:
                    frames.append((ops, inputs, values, pc, 1, total))
                    ops = op.branches[0].plan
                    inputs = (state,)
                    values = []
                    pc = 0
                    continue
                result = total
        elif op.tag == "Basis":
            indices = torch.arange(prod(op.shape), device=anchor.device)
            result = (indices == op.index).to(anchor.dtype).reshape(op.shape)
            result = result.expand(batch + op.shape)
        elif op.tag == "ConstTensor":
            result = constants[op.buf].expand(batch + op.shape)
        elif op.tag == "ContractFactors":
            matrix = values[op.args[0]]
            coefficients = tuple(
                values[i].flatten(start_dim=len(batch)) for i in op.args[1:]
            )
            out_size = prod(op.shape)
            partial = (
                matrix[..., :0, :0]
                .sum(dim=(-2, -1))
                .unsqueeze(-1)
                .expand(batch + (out_size,))
            )
            if op.rows:
                stride = matrix.shape[-2] // max(out_size, 1)
                for column, offset, *row in op.rows:
                    term = (
                        matrix[..., offset::stride, column]
                        if out_size
                        else matrix[..., :0, column]
                    )
                    for axis, factor in zip(row, coefficients, strict=True):
                        term = term * factor[..., axis].unsqueeze(-1)
                    partial = partial + term
            else:
                for factor in coefficients:
                    partial = partial * factor[..., :0].sum(-1, keepdim=True)
            result = partial.reshape(batch + op.shape)
        elif op.tag == "ContractCaptured":
            matrix = values[op.args[0]]
            captures = tuple(
                values[i].flatten(start_dim=len(batch)) for i in op.args[1:]
            )
            curried = captures[len(captures) - op.spine :]
            widths = tuple(v.shape[-1] for v in curried)
            stride = prod(widths)
            if op.rows:
                partial: Tensor | None = None
                for row in op.rows:
                    offset = 0
                    multiplier = 1
                    for coordinate, width in zip(
                        row[len(row) - op.spine :], widths, strict=True
                    ):
                        offset += coordinate * multiplier
                        multiplier *= width
                    term = matrix[..., offset::stride, row[0]]
                    for axis, capture in zip(row[1:], captures, strict=True):
                        term = term * capture[..., axis].unsqueeze(-1)
                    partial = term if partial is None else partial + term
                assert partial is not None
            else:
                partial = matrix[..., :0, :0].sum(dim=(-2, -1)).unsqueeze(-1)
                partial = partial.expand(batch + (prod(op.shape),))
                for capture in captures:
                    partial = partial * capture[..., :0].sum(-1, keepdim=True)
            result = partial.reshape(batch + op.shape)
        elif op.tag == "ContractStatic":
            matrix = values[op.args[0]]
            if op.columns:
                contracted = matrix[..., op.columns[0]]
                for col in op.columns[1:]:
                    contracted = contracted + matrix[..., col]
            else:
                contracted = matrix[..., :0].sum(-1)
            result = contracted.reshape(batch + op.shape)
        elif op.tag == "Einsum":
            result = torch.einsum(op.spec, *(values[i] for i in op.args))
        elif op.tag == "Mix":
            selector = values[op.args[0]]
            then_value, else_value = values[op.args[1]], values[op.args[2]]
            axes = batch + (1,) * len(op.shape)
            result = (
                selector[..., 0].reshape(axes) * then_value
                + selector[..., 1].reshape(axes) * else_value
            )
        elif op.tag == "Reshape":
            result = values[op.args[0]].reshape(batch + op.shape)
        elif op.tag == "Output":
            # A view of a compiled constant must not escape via forward.
            return values[op.args[0]].clone()
        else:
            raise ValueError(f"unknown tensor operation {op.tag}")
        values.append(result)
    raise ValueError("layout has no output")


@dataclass(frozen=True)
class DirectIfPlan:
    hole_slot: int
    hole_name: str
    x_shape: tuple[int, ...]
    x_width: int
    swap: bool
    normalize: bool


def direct_if_plan(ops: tuple[Op, ...], hole_names: tuple[str, ...]) -> DirectIfPlan | None:
    if len(ops) != 5 or len(hole_names) != 1:
        return None
    op0, op1, op2, op3, op4 = ops
    if (
        op0.tag != "Input"
        or op0.slot != 0
        or op0.shape != (2,)
        or op1.tag != "Input"
        or op1.slot != 1
        or op1.shape == (-1,)
        or op2.tag != "Hole"
        or op2.args != (1,)
        or op2.shape != op1.shape
        or op3.tag != "Mix"
        or op3.args not in ((0, 1, 2), (0, 2, 1))
        or op3.shape != op1.shape
        or op4.tag != "Output"
        or op4.args != (3,)
    ):
        return None
    return DirectIfPlan(
        hole_slot=op2.slot,
        hole_name=hole_names[op2.slot],
        x_shape=op1.shape,
        x_width=prod(op1.shape),
        swap=op3.args == (0, 2, 1),
        normalize=False,
    )
