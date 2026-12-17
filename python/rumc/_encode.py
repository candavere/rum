"""Coordinates for finite values. Function matrices have output rows."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from ._materialize import Device, target, validate_pair
from .errors import RumError, RumEvalError, RumShapeError
from .evaluate import Value, VClosure, VFalse, VTrue, VVec
from .frontend import BOOL, Node, Type
from .lir import dim, shape


@dataclass(frozen=True)
class FiniteMap:
    """A decoded coordinate matrix; it does not recover source syntax."""

    matrix: Tensor
    ty: Type

    def __call__(self, arg: Value | FiniteMap) -> Value | FiniteMap:
        assert self.ty.arg is not None and self.ty.result is not None
        v = encode(arg, self.ty.arg, device=self.matrix.device, dtype=self.matrix.dtype)
        y = self.matrix @ v.flatten()
        return decode(y.reshape(shape(self.ty.result)), self.ty.result)


def _guard(ty: Type) -> None:
    if dim(ty) > 1 << 24:
        raise RumError(
            "R0402",
            f"explicit encoding of {ty} exceeds 2^24 elements",
            hint="Use a factored compiled module instead.",
        )


def _interpret(node: Node, bindings: dict[int, Tensor], anchor: Tensor) -> Tensor:
    _guard(node.ty)
    if node.kind == "Var":
        assert node.binder is not None
        return bindings[node.binder]
    if node.kind in ("True", "False"):
        return anchor.new_tensor([1, 0] if node.kind == "True" else [0, 1])
    if node.kind == "If":
        c, t, f = node.children
        selector = _interpret(c, bindings, anchor)
        return selector[0] * _interpret(t, bindings, anchor) + selector[1] * _interpret(
            f, bindings, anchor
        )
    if node.kind == "App":
        fn, arg = node.children
        result = (
            _interpret(fn, bindings, anchor)
            @ _interpret(arg, bindings, anchor).flatten()
        )
        return result.reshape(shape(node.ty))
    assert node.kind == "Fun" and node.ty.arg is not None and node.binder is not None
    if not dim(node.ty):
        return anchor.new_empty(shape(node.ty))
    domain = node.ty.arg
    columns: list[Tensor] = []
    indices = torch.arange(dim(domain), device=anchor.device)
    for k in range(dim(domain)):
        coordinate = (indices == k).to(anchor.dtype).reshape(shape(domain))
        columns.append(
            _interpret(
                node.children[0], {**bindings, node.binder: coordinate}, anchor
            ).flatten()
        )
    return torch.stack(columns, dim=1) if columns else anchor.new_empty(shape(node.ty))


def encode(
    v: Value | FiniteMap, ty: Type, *, device: Device, dtype: torch.dtype
) -> Tensor:
    anchor = target(device, dtype)
    _guard(ty)
    if ty == BOOL and isinstance(v, (VTrue, VFalse)):
        return anchor.new_tensor([1, 0] if isinstance(v, VTrue) else [0, 1])
    if isinstance(v, VVec) and ty.kind == "Vec" and len(v.data) == ty.size:
        return anchor.new_tensor(v.data)
    if isinstance(v, FiniteMap) and v.ty == ty and tuple(v.matrix.shape) == shape(ty):
        return v.matrix.to(device=device, dtype=dtype).clone()
    if isinstance(v, VClosure) and v.fn.ty == ty:
        env = {
            k: encode(
                x,
                x.fn.ty
                if isinstance(x, VClosure)
                else Type("Vec", size=len(x.data))
                if isinstance(x, VVec)
                else BOOL,
                device=device,
                dtype=dtype,
            )
            for k, x in v.captured
        }
        return _interpret(v.fn, env, anchor)
    raise RumEvalError(f"cannot encode {type(v).__name__} as {ty}")


def decode(t: Tensor, ty: Type, *, atol: float = 0.0) -> Value | FiniteMap:
    if not isfinite(atol) or atol < 0:
        raise RumEvalError(f"invalid decoding tolerance {atol}")
    validate_pair(t.device, t.dtype)
    if tuple(t.shape) != shape(ty):
        raise RumShapeError(
            f"decoding {ty} expected {shape(ty)}, found {tuple(t.shape)}"
        )
    if ty.kind == "Vec":
        if not torch.isfinite(t).all().item():
            raise RumEvalError("vector is not finite")
        return VVec(tuple(float(t[i].item()) for i in range(t.numel())))
    if ty.kind == "Fun":
        if not torch.isfinite(t).all().item():
            raise RumEvalError("function matrix is not finite")
        return FiniteMap(t.clone(), ty)
    yes = torch.allclose(t, t.new_tensor([1, 0]), rtol=0, atol=atol)
    no = torch.allclose(t, t.new_tensor([0, 1]), rtol=0, atol=atol)
    if yes == no:
        raise RumEvalError("expected exactly one matching Boolean basis value")
    return VTrue() if yes else VFalse()
