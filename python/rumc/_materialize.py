"""Materialize verified, topologically ordered layouts directly on the target."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
from torch import Tensor

from ._store import BufferStore
from .errors import RumDeviceError
from .lir import Buffer, Layout, Op

Device = str | torch.device
_CPU = (torch.float32, torch.float64)
_CUDA = (*_CPU, torch.float16, torch.bfloat16)


def validate_pair(device: torch.device, dtype: torch.dtype) -> None:
    if not (
        (device.type == "cpu" and dtype in _CPU)
        or (device.type == "cuda" and dtype in _CUDA)
    ):
        raise RumDeviceError(
            f"unsupported target {device}, {dtype}",
            "Use CPU float32/float64 or CUDA float16/bfloat16/float32/float64.",
        )


def target(device: Device, dtype: torch.dtype) -> Tensor:
    """Also records device and dtype in modules with no constant buffers."""
    try:
        dev = torch.device(device)
        validate_pair(dev, dtype)
        return torch.empty(0, device=dev, dtype=dtype)
    except (AssertionError, TypeError, ValueError, RuntimeError) as exc:
        raise RumDeviceError(f"cannot allocate on {device}, {dtype}: {exc}") from exc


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


def materialize(
    layout: Layout,
    *,
    device: Device,
    dtype: torch.dtype,
    store: BufferStore,
) -> Plan:
    anchor = target(device, dtype)
    constants: dict[str, Tensor] = {}
    for buf in layout.buffers:
        key = (layout.hash, buf.name, anchor.device, dtype)
        constants[buf.name] = store.acquire(key, lambda b=buf: _constant(b, anchor))
    return Plan(layout.plan, constants, anchor)


def execute(
    ops: tuple[Op, ...],
    inputs: tuple[Tensor, ...],
    constants: dict[str, Tensor],
    anchor: Tensor,
    batch: tuple[int, ...],
    yield_ref: int | None = None,
) -> Tensor:
    """Run the finite linear fragment. No data-dependent host decisions."""
    values: list[Tensor] = []
    for op in ops:
        if op.tag in ("Input", "Param"):
            result = inputs[op.slot]
        elif op.tag == "Basis":
            indices = torch.arange(prod(op.shape), device=anchor.device)
            result = (indices == op.index).to(anchor.dtype).reshape(op.shape)
            result = result.expand(batch + op.shape)
        elif op.tag == "ConstTensor":
            result = constants[op.buf].expand(batch + op.shape)
        elif op.tag == "Einsum":
            result = torch.einsum(op.spec, *(values[i] for i in op.args))
        elif op.tag == "IfRegion":
            selector = values[op.args[0]]
            params = tuple(values[j] for j in op.args[1:])
            yes, no = op.branches
            then_value = execute(yes.plan, params, constants, anchor, batch, yes.result)
            else_value = execute(no.plan, params, constants, anchor, batch, no.result)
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
    if yield_ref is not None:
        return values[yield_ref]
    raise ValueError("layout has no output")
