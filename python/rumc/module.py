"""Compiled modules and weight modes for typed linear functions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isnan, prod, sqrt
from typing import Any, Literal, TypedDict, Unpack, cast

import torch
from torch import Tensor, nn

import rumc

from ._certificate import Certificate, certificate_hash
from ._materialize import (
    Binding,
    Device,
    device_mismatch,
    execute,
    materialize,
    validate_pair,
)
from ._store import DEFAULT_STORE, BufferKey, BufferStore
from .errors import (
    CertificateError,
    RumDeviceError,
    RumError,
    RumLinkError,
    RumModeError,
    RumShapeError,
)
from .frontend import Program, TypedProgram, check, pretty
from .lir import Layout, Slot, canonical, make_layout, show

Mode = Literal["frozen", "trainable", "type_only"]


@dataclass(frozen=True)
class Signature:
    inputs: tuple[Slot, ...]
    output: Slot


def _strided(x: object) -> bool:
    return isinstance(x, Tensor) and x.layout == torch.strided


class CompiledModule(nn.Module):
    """The frozen compiled weights compute the program in true-first coordinates.

    Pass unbatched inputs or give every input the same leading batch size.
    Call link before running a program that declares externs.
    """

    _target: Tensor
    _mode: Mode

    def __init__(
        self,
        program: TypedProgram | Program | str,
        *,
        mode: Mode = "frozen",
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
        if pinning != "none" or elaborate:
            raise RumModeError(
                "pinning and elaboration are not supported",
                'Use pinning="none" and elaborate=False.',
            )
        typed = program if isinstance(program, TypedProgram) else check(program)
        self._source = pretty(typed)
        self._loaded_ir_version: int | None = None
        self._options = {"slack": slack, "pinning": pinning, "elaborate": elaborate}
        self._max_plan_ops = max_plan_ops
        self._slack = slack
        self._layout = make_layout(
            typed,
            max_dense_elems=max_dense_elems,
            max_nat_support=max_nat_support,
            max_plan_ops=max_plan_ops,
            slack=slack,
        )
        self._store = DEFAULT_STORE if store is None else store
        plan = materialize(
            self._layout,
            device=device,
            dtype=dtype,
            store=self._store,
        )
        self._ops = plan.ops
        self._signature = Signature(self._layout.inputs, self._layout.output)
        self._budget = max_dense_elems
        self._nat_limit = max_nat_support
        self.register_buffer("_target", plan.anchor, persistent=False)
        self._names = tuple(plan.constants)
        for name, tensor in plan.constants.items():
            self.register_buffer(name, tensor, persistent=True)

        self._mode = "frozen"
        self._store.bind(self, self._buffer_keys())
        self.set_mode(mode, generator=generator)

    def _buffer_keys(self) -> frozenset[BufferKey]:
        return frozenset(
            (self._layout.hash, name, self._target.device, self._target.dtype)
            for name in self._names
        )

    def _share_frozen(self) -> None:
        """Rebind a frozen link copy to the compiled cache."""
        if self._mode == "frozen":
            plan = materialize(
                self._layout,
                device=self._target.device,
                dtype=self._target.dtype,
                store=self._store,
            )
            self._buffers = self._buffers | plan.constants
            self._store.bind(self, self._buffer_keys())

    @property
    def mode(self) -> Mode:
        return self._mode

    def set_mode(self, mode: Mode, *, generator: torch.Generator | None = None) -> None:
        """Switch all compiled weights together. Optimizers need new parameter lists.

        Not thread-safe. Only one set_mode may run at a time per process,
        including across modules sharing a BufferStore. Freezing restores
        the compiled values. type_only requires an explicit CPU generator.
        """
        if mode not in ("frozen", "trainable", "type_only"):
            raise RumModeError(f"unknown weight mode {mode!r}")
        if mode == "type_only":
            if (
                not isinstance(generator, torch.Generator)
                or generator.device.type != "cpu"
            ):
                raise RumModeError("type_only needs an explicit CPU torch.Generator")
        elif generator is not None:
            raise RumModeError(f"mode {mode!r} does not use a generator")
        if mode == self._mode:
            return

        # Commit only after all allocations, conversions, and registrations
        # have succeeded. Leave caller-owned RNG state unchanged on failure.
        buffers = self._buffers.copy()
        parameters = self._parameters.copy()
        if mode == "frozen":
            with self._store.reserve() as (reserve, publish):
                plan = materialize(
                    self._layout,
                    device=self._target.device,
                    dtype=self._target.dtype,
                    store=self._store,
                    reserve=reserve,
                )
                for name in self._names:
                    parameters.pop(name)
                    buffers[name] = plan.constants[name]
                publish(self)
                self._buffers = buffers
                self._parameters = parameters
                self._mode = mode
            return
        rng_state = None
        if mode == "trainable":
            plan = materialize(
                self._layout,
                device=self._target.device,
                dtype=self._target.dtype,
                store=self._store,
            )
            for name in self._names:
                buffers.pop(name, None)
                parameters[name] = nn.Parameter(plan.constants[name].detach().clone())
        else:
            rng = generator.clone_state() if generator is not None else None
            for name in self._names:
                ref: Tensor = getattr(self, name)
                if rng is not None:
                    scale = sqrt(max(1, ref.shape[-1])) if ref.ndim > 1 else 1.0
                    sample = torch.randn(
                        ref.shape, device="cpu", dtype=torch.float64, generator=rng
                    )
                    value = (sample / scale).to(dtype=ref.dtype).to(device=ref.device)
                else:
                    value = ref.detach().clone()
                buffers.pop(name, None)
                parameters[name] = nn.Parameter(value)
            if generator is not None and rng is not None:
                rng_state = rng.get_state()
        self._store.replace_binding(self, frozenset())
        if generator is not None and rng_state is not None:
            generator.set_state(rng_state)
        self._buffers = buffers
        self._parameters = parameters
        self._mode = mode

    @property
    def signature(self) -> Signature:
        return self._signature

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def target(self) -> Tensor:
        return self._target

    @property
    def max_dense_elems(self) -> int:
        return self._budget

    @property
    def max_nat_support(self) -> int:
        return self._nat_limit

    @property
    def max_plan_ops(self) -> int:
        return self._max_plan_ops

    def lir(self) -> str:
        return show(self._layout)

    def forward(self, *args: Tensor) -> Tensor:
        if self._layout.holes:
            raise RumLinkError(
                "unbound externs: " + ", ".join(h.name for h in self._layout.holes),
                "Call link with one module per extern.",
            )
        return self.run_bound(args, ())

    def run_bound(self, args: tuple[Tensor, ...], holes: tuple[Binding, ...]) -> Tensor:
        slots = self._signature.inputs
        if len(args) != len(slots):
            raise RumShapeError(f"expected {len(slots)} inputs, found {len(args)}")
        anchor = self._target
        batch: tuple[int, ...] = ()
        for i, (slot, x) in enumerate(zip(slots, args, strict=True)):
            if not _strided(x):
                raise RumShapeError(f"slot {i} ({slot.name}) needs a strided tensor")
            if x.dtype != anchor.dtype or x.device != anchor.device:
                raise device_mismatch(f"slot {i} ({slot.name})", anchor, x)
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
        return execute(
            self._ops, args, constants, anchor, batch, self._nat_limit, holes
        )

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> CompiledModule:
        try:
            probe = fn(self._target)
        except (AssertionError, RuntimeError, TypeError) as exc:
            raise RumDeviceError(
                f"cannot move compiled buffers: {exc}; supported devices: (cpu, cuda)"
            ) from exc
        validate_pair(probe.device, probe.dtype)
        if self._mode != "frozen":
            super()._apply(fn, recurse=recurse)  # pyright: ignore[reportUnknownMemberType]
            return self
        # Frozen buffers may also be referenced by another module.
        # Build replacements before swapping so a failed allocation is harmless.
        updated = {name: fn(getattr(self, name)) for name in self._names}
        unshared = any(new is not getattr(self, name) for name, new in updated.items())
        self._target = probe
        for name, new in updated.items():
            setattr(self, name, new)
        if unshared:
            self._store.bind(self, frozenset())
        return self

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        for name in self._names:
            value: Tensor = getattr(self, name)
            destination[prefix + name] = (
                value if keep_vars else value.detach()
            ).clone()
        destination[prefix + "_extra_state"] = self.get_extra_state()

    def certify(self) -> Certificate:
        """Compare compiled tensors with fresh constants; holes are not checked."""
        externs = [hole.name for hole in self._layout.holes]
        result: Certificate = {
            "status": "type_only" if self.mode == "type_only" else "valid",
            "hash": certificate_hash(canonical(self._layout)),
            "ir_version": self._layout.version,
            "rumc_version": rumc.__version__,
            "max_abs_deviation": None,
            "externs": externs,
            "scope": "beyond_paper_theorems" if externs else "paper_theorem",
            "proof": "tests_only" if externs else "paper_and_tests",
        }
        if self._loaded_ir_version is not None:
            result["loaded_ir_version"] = self._loaded_ir_version
        if self.mode != "type_only":
            fresh = materialize(
                self._layout, device=self.target.device, dtype=self.target.dtype,
                store=BufferStore(),
            )
            deviation = 0.0
            for name, ref in fresh.constants.items():
                current: Tensor = getattr(self, name)
                if not torch.equal(ref, current):
                    result["status"] = "modified"
                    delta = (ref.double() - current.detach().double()).abs()
                    value = float(delta.max().item()) if delta.numel() else 0.0
                    deviation = max(deviation, float("inf") if isnan(value) else value)
            result["max_abs_deviation"] = deviation
        return result

    def get_extra_state(self) -> dict[str, object]:
        return {
            "source": self._source, "mode": self.mode, "hash": self._layout.hash,
            "ir_version": self._layout.version, "rumc_version": rumc.__version__,
            **self._options,
        }

    def _validate_extra(self, state: object) -> int:
        if not isinstance(state, dict):
            raise CertificateError("invalid compiled metadata")
        saved = cast(dict[Any, Any], state)
        if saved == {"mode": self.mode, "hash": self._layout.hash}:
            return self._layout.version
        version = saved.get("ir_version")
        source = saved.get("source")
        if (
            set(saved) != set(self.get_extra_state())
            or type(version) is not int or version < 1
            or not isinstance(source, str)
            or not isinstance(saved.get("rumc_version"), str)
            or not isinstance(saved.get("hash"), str)
            or saved.get("mode") != self.mode
            or any(type(saved.get(k)) is not type(v) or saved[k] != v
                   for k, v in self._options.items())
        ):
            raise CertificateError("invalid compiled metadata or incompatible mode/options")
        try:
            layout = make_layout(
                check(source), max_dense_elems=self._budget,
                max_nat_support=self._nat_limit, max_plan_ops=self._max_plan_ops,
                slack=self._slack,
            )
        except (RumError, ValueError) as exc:
            raise CertificateError("cannot compile the saved source") from exc
        if layout.hash != self._layout.hash or (
            version == self._layout.version and saved["hash"] != layout.hash
        ):
            raise CertificateError("saved source or hash differs from the compiled layout")
        return version

    def set_extra_state(self, state: dict[str, object]) -> None:
        self._loaded_ir_version = self._validate_extra(state)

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
        expected.add(prefix + "_extra_state")
        actual = {name for name in state_dict if name.startswith(prefix)}
        if expected != actual:
            raise CertificateError(
                f"compiled state keys differ: {sorted(expected ^ actual)}"
            )
        version = self._validate_extra(state_dict[prefix + "_extra_state"])
        if self._mode == "frozen" or version != self._layout.version:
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
                    or incoming.dtype != ref.dtype
                    or incoming.layout != ref.layout
                    or not torch.equal(ref, incoming.to(ref.device))
                    or (
                        self._mode == "frozen"
                        and not torch.equal(ref, getattr(self, name))
                    )
                ):
                    raise CertificateError(
                        f"compiled weight {prefix + name} differs from its layout"
                    )
        if self._mode != "frozen":
            replacements: list[tuple[Tensor, Tensor]] = []
            for name in self._names:
                current: Tensor = getattr(self, name)
                weight = state_dict[prefix + name]
                if (
                    not isinstance(weight, Tensor)
                    or weight.shape != current.shape
                    or weight.layout != torch.strided
                ):
                    raise CertificateError(f"invalid parameter {prefix + name}")
                replacements.append((current, weight.detach().to(current, copy=True)))
            with torch.no_grad():
                for param, value in replacements:
                    param.copy_(value)
        self._loaded_ir_version = version

    def to_dense(self) -> Tensor:
        """Return the tensor in output-first, reversed curried argument order."""
        if self._layout.holes:
            raise RumLinkError("a plan with unbound externs has no dense tensor")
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
            largest_name = "none"
            largest_elems = 0
            for buf in self._layout.buffers:
                buf_elems = prod(buf.shape)
                if buf_elems >= largest_elems:
                    largest_name = buf.name
                    largest_elems = buf_elems
            ty_desc = " -> ".join(
                str(s.ty) for s in (*slots, self.signature.output)
            )
            raise RumError(
                "R0402",
                f"dense tensor needs {size} elements, budget {self._budget}; "
                f"largest buffer {largest_name} ({largest_elems} elems), type {ty_desc}",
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
            outputs.append(self.forward(*args).mT)
        return torch.cat(outputs, dim=-1).reshape(
            self.signature.output.shape + tuple(reversed(dims))
        )


class _CompileOptions(TypedDict, total=False):
    mode: Mode
    device: Device
    dtype: torch.dtype
    max_dense_elems: int
    max_nat_support: int
    max_plan_ops: int
    elaborate: bool
    slack: int
    pinning: str
    generator: torch.Generator | None
    store: BufferStore | None


def compile(
    program: TypedProgram | Program | str, **kwargs: Unpack[_CompileOptions]
) -> CompiledModule:
    return CompiledModule(program, **kwargs)
