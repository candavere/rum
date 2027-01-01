"""Bind an opaque neural module to each declared external function."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from inspect import getattr_static
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

from ._certificate import Certificate
from ._materialize import (
    Binding,
    Device,
    DirectIfPlan,
    check_hole_output,
    device_mismatch,
    direct_if_plan,
)
from ._store import BufferStore
from .errors import RumError, RumLinkError, RumModeError, RumShapeError
from .frontend import HoleSpec, Program, Type, TypedProgram
from .lir import dim
from .module import CompiledModule, Mode

BoolOutputs = Literal["as_is", "softmax"]


def probe_width(ty: Type) -> int:
    # Nat has symbolic support. Check the least nonempty support here
    # and validate actual lengths at call time, never infer a global cutoff.
    return 1 if ty.kind == "Nat" else dim(ty)


def _check_result(spec: HoleSpec, x: Tensor, value: object, limit: int) -> Tensor:
    dynamic = spec.out_type.kind == "Nat"
    width = f"1..{limit}" if dynamic else dim(spec.out_type)
    expected = f"[2, {width}] on {x.device} with {x.dtype}"
    if not isinstance(value, Tensor):
        raise RumLinkError(
            f"hole {spec.name} expected {expected}, found {type(value).__name__}"
        )
    if (
        value.ndim != 2
        or value.shape[0] != 2
        or (not 1 <= value.shape[1] <= limit if dynamic else value.shape[1] != width)
        or value.dtype != x.dtype
        or value.device != x.device
        or value.layout != torch.strided
    ):
        raise RumLinkError(
            f"hole {spec.name} expected {expected}, found {tuple(value.shape)} on {value.device} with {value.dtype}"
        )
    return value


def _state(
    module: nn.Module,
) -> tuple[dict[str, Tensor], dict[tuple[str, str], object]]:
    tensors = {
        name: t.detach().clone()
        for name, t in (*module.named_parameters(), *module.named_buffers())
    }
    scalars: dict[tuple[str, str], object] = {}
    seen: dict[int, int] = {}

    def snapshot(value: object) -> object:
        kind = type(value)
        if kind in (int, float, str, bool, bytes, type(None)):
            return (kind, repr(value))
        if isinstance(value, Tensor):
            key = f"attribute:{len(tensors)}"
            tensors[key] = value.detach().clone()
            return (Tensor, key)
        if kind in (list, tuple, dict, set, frozenset):
            identity = id(value)
            if identity in seen:
                return ("reference", seen[identity])
            seen[identity] = len(seen)
            if kind is dict:
                items = cast(dict[object, object], value).items()
                return (kind, tuple((snapshot(k), snapshot(v)) for k, v in items))
            seq = cast(Iterable[object], value)
            return (kind, tuple(snapshot(item) for item in seq))
        return kind

    framework_fields = vars(nn.Module())
    for path, sub in cast(Iterable[tuple[str, nn.Module]], module.named_modules()):
        for key, value in vars(sub).items():
            if key not in framework_fields or key == "training":
                scalars[path, key] = snapshot(value)
    return tensors, scalars


def _probe(spec: HoleSpec, hole: nn.Module, target: Tensor, limit: int) -> None:
    # Probe copies, not live parameters. Eval, stochastic layers and bad
    # forward methods must not change caller-owned state or training flags.
    shape = (2, probe_width(spec.in_type))
    device = target.device
    devices = [device.index] if device.type == "cuda" else []
    stage = "meta"
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=devices):  # pyright: ignore[reportUnknownMemberType]
            meta = deepcopy(hole).eval().to(device="meta", dtype=target.dtype)
            mx = torch.empty(shape, device="meta", dtype=target.dtype)
            _check_result(spec, mx, meta(mx), limit)
            stage = "eval"
            candidate = deepcopy(hole).eval().to(device=device, dtype=target.dtype)
            rng = torch.Generator(device=device).manual_seed(0)
            x = torch.randn(shape, generator=rng, device=device, dtype=target.dtype)
            saved, scalars = _state(candidate)
            cpu_state = torch.random.get_rng_state()
            gpu_state = torch.cuda.get_rng_state(device) if devices else None

            def run() -> Tensor:
                value = _check_result(spec, x, candidate(x.clone()), limit)
                now, attrs = _state(candidate)
                if (
                    saved.keys() != now.keys()
                    or attrs != scalars
                    or any(not torch.equal(t, now[k]) for k, t in saved.items())
                ):
                    raise RumLinkError(f"hole {spec.name} updates state in eval mode")
                return value

            first = run().clone()
            second = run()
            if (
                not torch.equal(first, second)
                or not torch.equal(cpu_state, torch.random.get_rng_state())
                or (
                    gpu_state is not None
                    and not torch.equal(gpu_state, torch.cuda.get_rng_state(device))
                )
            ):
                raise RumLinkError(
                    f"hole {spec.name} is not deterministic in eval mode"
                )
    except RumLinkError:
        raise
    except Exception as exc:
        expected = (
            "1.." + str(limit)
            if spec.out_type.kind == "Nat"
            else str(dim(spec.out_type))
        )
        raise RumLinkError(
            f"hole {spec.name} expected {shape} -> (2, {expected}); {stage} check failed: {exc}"
        ) from exc


class LinkedModule(nn.Module):
    """Run a compiled program with its external modules.

    Each hole must return the same output for the same input in eval mode.
    Training may use stochastic layers. The linker probes a copy twice
    and checks registered tensors and ordinary Python container state.
    """

    def __init__(
        self,
        compiled: CompiledModule,
        holes: Mapping[str, nn.Module],
        *,
        bool_outputs: BoolOutputs = "as_is",
    ) -> None:
        super().__init__()
        if bool_outputs not in ("as_is", "softmax"):
            raise RumLinkError(
                f"unknown bool_outputs {bool_outputs!r}", "Use 'as_is' or 'softmax'."
            )
        specs = compiled.layout.holes
        names = {spec.name for spec in specs}
        missing = names.difference(holes)
        extra = [str(name) for name in holes if name not in names]
        if missing or extra:
            raise RumLinkError(
                f"missing holes {sorted(missing)}; extra holes {sorted(extra)}"
            )
        for spec in specs:
            hole = holes[spec.name]
            if not isinstance(hole, nn.Module):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise RumLinkError(
                    f"hole {spec.name} expected an nn.Module, found {type(hole).__name__}"
                )
            for ty in (spec.in_type, spec.out_type):
                width = probe_width(ty)
                if ty.kind != "Nat" and width > compiled.max_dense_elems:
                    raise RumError(
                        "R0402",
                        f"hole {spec.name} needs {width} features for {ty}, budget {compiled.max_dense_elems}",
                        hint="Use smaller feature dimensions or raise max_dense_elems when compiling.",
                    )
            _probe(spec, hole, compiled.target, compiled.max_nat_support)
        self.compiled = compiled
        self.holes = nn.ModuleDict()
        self.bool_outputs: BoolOutputs = bool_outputs
        hole_names = tuple(spec.name for spec in compiled.layout.holes)
        self._direct_if: DirectIfPlan | None = direct_if_plan(compiled._ops, hole_names)  # pyright: ignore[reportPrivateUsage]
        for spec in specs:
            child = holes[spec.name].to(
                device=compiled.target.device, dtype=compiled.target.dtype
            )
            # Legal source identifiers such as "forward" can also be
            # ModuleDict method names. Resolve these through key lookup.
            if hasattr(self.holes, spec.name):
                self.holes._modules[spec.name] = child  # pyright: ignore[reportPrivateUsage]
            else:
                self.holes[spec.name] = child

    @property
    def mode(self) -> Mode:
        return self.compiled.mode

    def certify(self) -> Certificate:
        """Certify the compiled program, not the linked modules."""
        return self.compiled.certify()

    def set_mode(self, mode: Mode, *, generator: torch.Generator | None = None) -> None:
        """Switch only the compiled weights. Not thread-safe: only one set_mode
        may run per process at a time, even for modules sharing a BufferStore.
        """
        self.compiled.set_mode(mode, generator=generator)

    def _preflight_holes(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        *,
        strict: bool,
        copy_check: bool = False,
    ) -> None:
        # PyTorch normally copies the compiled child before validating its
        # siblings. Preflight ordinary hole tensors without invoking hooks
        # or custom loaders early (their behavior remains PyTorch's).
        if getattr_static(self, "_load_state_dict_pre_hooks") or getattr_static(
            self, "_load_state_dict_post_hooks"
        ):
            return
        expected: set[str] = set()
        ordinary = True
        opaque: list[str] = []
        with torch.no_grad():
            named = self.holes.named_modules(remove_duplicate=False)  # pyright: ignore[reportUnknownVariableType]
            for path, mod in cast(Iterable[tuple[str, nn.Module]], named):
                if any(not p or path.startswith(p + ".") for p in opaque):
                    continue
                if (
                    getattr_static(mod, "_load_from_state_dict")
                    is not getattr_static(nn.Module, "_load_from_state_dict")
                    or type(mod).set_extra_state is not nn.Module.set_extra_state
                    or getattr_static(mod, "_load_state_dict_pre_hooks")
                    or getattr_static(mod, "_load_state_dict_post_hooks")
                ):
                    ordinary = False
                    opaque.append(path)
                    continue
                stem = prefix + "holes." + (path + "." if path else "")
                tensors: dict[str, Tensor | None] = dict(mod._parameters)  # pyright: ignore[reportPrivateUsage]
                tensors.update(
                    (name, value)
                    for name, value in mod._buffers.items()  # pyright: ignore[reportPrivateUsage]
                    if name not in mod._non_persistent_buffers_set  # pyright: ignore[reportPrivateUsage]
                )
                for name, current in tensors.items():
                    if current is None:
                        continue
                    key = stem + name
                    expected.add(key)
                    if key not in state_dict:
                        continue
                    incoming = state_dict[key]
                    if not isinstance(incoming, Tensor):
                        raise RuntimeError(f"Expected tensor for {key}")  # noqa: TRY004
                    if current.ndim == 0 and incoming.ndim == 1 and incoming.numel():
                        incoming = incoming[0]
                    if current.shape != incoming.shape:
                        raise RuntimeError(
                            f"size mismatch for {key}: {incoming.shape} vs {current.shape}"
                        )
                    if (
                        current.layout != torch.strided
                        or incoming.layout != torch.strided
                    ):
                        ordinary = False
                    elif copy_check and not current.is_meta:
                        torch.empty_like(current).copy_(incoming)
            if strict and ordinary:
                actual = {k for k in state_dict if k.startswith(prefix + "holes.")}
                if actual != expected:
                    raise RuntimeError(
                        f"hole state keys differ: {sorted(actual ^ expected)}"
                    )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        if strict:
            self._preflight_holes(state_dict, "", strict=True)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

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
        self._preflight_holes(
            state_dict,
            prefix,
            strict=False,
            copy_check=not local_metadata.get("assign_to_params_buffers", False),
        )
        super()._load_from_state_dict(  # pyright: ignore[reportPrivateUsage,reportUnknownMemberType]
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _run_direct_if(self, args: tuple[Tensor, ...]) -> Tensor:
        compiled = self.compiled
        if len(args) != 2:
            raise RumShapeError(f"expected 2 inputs, found {len(args)}")
        b, x = args
        anchor = compiled.target
        if b.layout != torch.strided:
            raise RumShapeError("slot 0 (b) needs a strided tensor")
        if x.layout != torch.strided:
            raise RumShapeError("slot 1 (x) needs a strided tensor")
        for i, arg in enumerate(args):
            if arg.dtype != anchor.dtype or arg.device != anchor.device:
                raise device_mismatch(f"slot {i}", anchor, arg)
        plan = self._direct_if
        assert plan is not None
        x_shape = plan.x_shape
        batched = b.ndim == 2
        if batched:
            n = b.shape[0]
            if b.shape[1] != 2:
                raise RumShapeError(f"slot 0 expected {(n, 2)}, found {tuple(b.shape)}")
            if x.shape != (n, *x_shape):
                raise RumShapeError(
                    f"slot 1 expected {(n, *x_shape)}, found {tuple(x.shape)}"
                )
            h_in = x if x.ndim == 2 else x.reshape(n, plan.x_width)
        else:
            if b.shape != (2,):
                raise RumShapeError(f"slot 0 expected (2,), found {tuple(b.shape)}")
            if x.shape != x_shape:
                raise RumShapeError(f"slot 1 expected {x_shape}, found {tuple(x.shape)}")
            n = 1
            h_in = x.reshape(1, plan.x_width)
        hole_out = self.holes[plan.hole_name](h_in.clone())
        hole_out = check_hole_output(
            plan.hole_name, x, hole_out, n, plan.x_width, compiled.max_nat_support
        )
        if batched:
            mapped = hole_out if hole_out.shape == x.shape else hole_out.reshape(x.shape)
            s0 = b[:, 0:1]
            s1 = b[:, 1:2]
            if len(x_shape) != 1:
                axes = (n,) + (1,) * len(x_shape)
                s0 = s0.reshape(axes)
                s1 = s1.reshape(axes)
        else:
            mapped = hole_out.reshape(x_shape)
            s0 = b[0]
            s1 = b[1]
        if plan.swap:
            return torch.addcmul(s1 * x, s0, mapped)
        return torch.addcmul(s0 * x, s1, mapped)

    def forward(self, *args: Tensor) -> Tensor:
        if self._direct_if is not None and self.bool_outputs == "as_is":
            return self._run_direct_if(args)
        bindings = tuple(
            Binding(
                spec.name,
                self.holes[spec.name],
                self.bool_outputs == "softmax"
                and spec.out_type.kind in ("Bool", "Nat"),
            )
            for spec in self.compiled.layout.holes
        )
        return self.compiled.run_bound(args, bindings)


def link(
    program: TypedProgram | Program | str | CompiledModule,
    holes: Mapping[str, nn.Module],
    *,
    mode: Mode | None = None,
    device: Device | None = None,
    dtype: torch.dtype | None = None,
    bool_outputs: BoolOutputs = "as_is",
    max_nat_support: int | None = None,
    store: BufferStore | None = None,
    generator: torch.Generator | None = None,
) -> LinkedModule:
    """Bind every extern to a module with matching feature dimensions.

    Source programs default to frozen CPU float32. Linking an existing plan
    preserves its settings and shares frozen buffers. Trainable parameters
    stay private.
    """
    if isinstance(program, CompiledModule):
        if store is not None or (
            max_nat_support is not None and max_nat_support != program.max_nat_support
        ):
            raise RumLinkError(
                "cannot change store or support on an existing compiled plan",
                "Set these options at compile time.",
            )
        compiled = deepcopy(program)
        if device is not None or dtype is not None:
            compiled.to(device=device, dtype=dtype)
        if mode is not None:
            compiled.set_mode(mode, generator=generator)
        elif generator is not None:
            raise RumModeError("generator requires mode='type_only'")
    else:
        compiled = CompiledModule(
            program,
            mode="frozen" if mode is None else mode,
            device="cpu" if device is None else device,
            dtype=torch.float32 if dtype is None else dtype,
            max_nat_support=4096 if max_nat_support is None else max_nat_support,
            store=store,
            generator=generator,
        )
    compiled._share_frozen()  # pyright: ignore[reportPrivateUsage]
    return LinkedModule(compiled, holes, bool_outputs=bool_outputs)
