"""Frozen modules built from typed linear functions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

import torch
from torch import Tensor, nn

from ._materialize import Device, execute, materialize, validate_pair
from ._store import DEFAULT_STORE, BufferStore
from .errors import (
    CertificateError,
    RumDeviceError,
    RumError,
    RumModeError,
    RumShapeError,
)
from .frontend import Program, TypedProgram, check
from .lir import Slot, make_layout, show


@dataclass(frozen=True)
class Signature:
    inputs: tuple[Slot, ...]
    output: Slot


def _strided(x: object) -> bool:
    return isinstance(x, Tensor) and x.layout == torch.strided


class CompiledModule(nn.Module):
    """The frozen compiled weights compute the program in true-first coordinates.

    Each input must be either unbatched or carry one consistent leading batch
    axis. This implementation accepts the closed Boolean, vector, Nat and function language.
    """

    _target: Tensor

    def __init__(
        self,
        program: TypedProgram | Program | str,
        *,
        mode: str = "frozen",
        device: Device = "cpu",
        dtype: torch.dtype = torch.float32,
        max_dense_elems: int = 1 << 24,
        max_nat_support: int = 4096,
        max_plan_ops: int = 1 << 20,
        elaborate: bool = False,
        slack: int = 0,
        pinning: str = "none",
        generator: torch.Generator | None = None,
        store: BufferStore | None = None,
    ) -> None:
        super().__init__()
        if mode != "frozen" or pinning != "none" or generator is not None or elaborate:
            raise RumModeError(
                "only strict frozen programs are supported",
                "Use frozen mode, no pinning or generator, and elaborate=False.",
            )
        typed = program if isinstance(program, TypedProgram) else check(program)
        self._layout = make_layout(
            typed,
            max_dense_elems=max_dense_elems,
            max_nat_support=max_nat_support,
            max_plan_ops=max_plan_ops,
            slack=slack,
        )
        plan = materialize(
            self._layout,
            device=device,
            dtype=dtype,
            store=DEFAULT_STORE if store is None else store,
        )
        self._ops = plan.ops
        self._signature = Signature(self._layout.inputs, self._layout.output)
        self._budget = max_dense_elems
        self._nat_limit = max_nat_support
        self.register_buffer("_target", plan.anchor, persistent=False)
        self._names = tuple(plan.constants)
        for name, tensor in plan.constants.items():
            self.register_buffer(name, tensor, persistent=True)

    @property
    def signature(self) -> Signature:
        return self._signature

    def lir(self) -> str:
        return show(self._layout)

    def forward(self, *args: Tensor) -> Tensor:
        slots = self._signature.inputs
        if len(args) != len(slots):
            raise RumShapeError(f"expected {len(slots)} inputs, found {len(args)}")
        anchor = self._target
        batch: tuple[int, ...] = ()
        for i, (slot, x) in enumerate(zip(slots, args, strict=True)):
            if not _strided(x):
                raise RumShapeError(f"slot {i} ({slot.name}) needs a strided tensor")
            if x.dtype != anchor.dtype or x.device != anchor.device:
                raise RumDeviceError(
                    f"slot {i} ({slot.name}) expected {anchor.device} "
                    f"{anchor.dtype}, found {x.device} {x.dtype}"
                )
            if i == 0 and x.ndim == len(slot.shape) + 1:
                batch = (x.shape[0],)
            if slot.shape == (-1,):
                if (
                    x.ndim != len(batch) + 1
                    or tuple(x.shape[:-1]) != batch
                    or not 1 <= x.shape[-1] <= self._nat_limit
                ):
                    raise RumShapeError(
                        f"slot {i} ({slot.name}) expected batch {batch} and Nat support in "
                        f"1..{self._nat_limit}, found {tuple(x.shape)}",
                        "Keep one nonempty support axis within max_nat_support.",
                    )
            elif tuple(x.shape) != batch + slot.shape:
                raise RumShapeError(
                    f"slot {i} ({slot.name}) expected {batch + slot.shape}, "
                    f"found {tuple(x.shape)}"
                )
        constants = {name: getattr(self, name) for name in self._names}
        return execute(self._ops, args, constants, anchor, batch, self._nat_limit)

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> CompiledModule:
        try:
            probe = fn(self._target)
        except (AssertionError, RuntimeError, TypeError) as exc:
            raise RumDeviceError(f"cannot move compiled buffers: {exc}") from exc
        validate_pair(probe.device, probe.dtype)
        # There are no child modules or trainable parameters in a frozen plan.
        # Build replacements before swapping so a failed allocation is harmless.
        updated = {name: fn(getattr(self, name)) for name in self._names}
        self._target = probe
        for name, new in updated.items():
            setattr(self, name, new)
        return self

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        for name in self._names:
            destination[prefix + name] = getattr(self, name).clone()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Frozen loads are comparisons only, including under a parent module.
        expected = {prefix + name for name in self._names}
        actual = {name for name in state_dict if name.startswith(prefix)}
        if expected != actual:
            raise CertificateError(
                f"frozen state keys differ: {sorted(expected ^ actual)}"
            )
        fresh = materialize(
            self._layout,
            device=self._target.device,
            dtype=self._target.dtype,
            store=BufferStore(),
        )
        for name, ref in fresh.constants.items():
            incoming = state_dict[prefix + name]
            if (
                not isinstance(incoming, Tensor)
                or not torch.equal(ref, incoming.to(ref.device))
                or not torch.equal(ref, getattr(self, name))
            ):
                raise CertificateError(
                    f"frozen buffer {prefix + name} differs from its layout"
                )

    def to_dense(self) -> Tensor:
        """Return the tensor in output-first, reversed curried argument order."""
        slots = self.signature.inputs
        if slots and any(s.ty.kind == "Nat" for s in (*slots, self.signature.output)):
            raise RumError(
                "R0403",
                "a function over Nat has no finite dense tensor",
                hint="Apply the function to a finite support with forward.",
            )
        dims = [prod(s.shape) for s in slots]
        if self.signature.output.ty.kind == "Nat":
            support = self._layout.nat_output_support
            if support is None:
                raise RumError("IE0001", "missing closed Nat output support")
            size = support
        else:
            size = prod(dims) * prod(self.signature.output.shape)
        if size > self._budget:
            raise RumError(
                "R0402",
                f"dense tensor needs {size} elements, budget {self._budget}",
                hint="Use forward or increase max_dense_elems.",
            )
        if not dims:
            return self.forward()
        if not size:
            return self._target.new_empty(
                self.signature.output.shape + tuple(reversed(dims))
            )
        # Avoid constructing an identity of size product(dims) squared.
        width = min(1024, max(1, self._budget // sum(dims)))
        outputs: list[Tensor] = []
        dev = self._target.device
        for start in range(0, prod(dims), width):
            end = min(start + width, prod(dims))
            idx = torch.arange(start, end, device=dev)
            args: list[Tensor] = []
            for d, slot in zip(dims, slots, strict=True):
                row = idx.remainder(d)
                basis = (row.unsqueeze(1) == torch.arange(d, device=dev)).to(
                    self._target.dtype
                )
                args.append(basis.reshape((end - start,) + slot.shape))
                idx = idx // d
            outputs.append(self.forward(*args))
        return (
            torch.cat(outputs)
            .T.contiguous()
            .reshape(self.signature.output.shape + tuple(reversed(dims)))
        )


def compile(program: TypedProgram | Program | str, **kwargs: Any) -> CompiledModule:
    return CompiledModule(program, **kwargs)
