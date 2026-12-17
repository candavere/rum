"""Coordinates for finite values. Function matrices have output rows."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from ._materialize import Device, target, validate_pair
from .errors import RumError, RumEvalError, RumShapeError
from .evaluate import Value, VClosure, VFalse, VNat, VTrue, VVec
from .frontend import BOOL, NAT, Node, Type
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
    if ty != NAT and dim(ty) > 1 << 24:
        raise RumError(
            "R0402",
            f"explicit encoding of {ty} exceeds 2^24 elements",
            hint="Use a factored compiled module instead.",
        )


def _join(a: Tensor, b: Tensor, ty: Type) -> Tensor:
    if ty == NAT:
        length = max(a.shape[-1], b.shape[-1])
        return torch.nn.functional.pad(
            a, (0, length - a.shape[-1])
        ) + torch.nn.functional.pad(b, (0, length - b.shape[-1]))
    return a + b


@dataclass
class _Deferred:
    node: Node
    bindings: dict[int, _Binding]
    tensor: Tensor | None = None


_Binding = Tensor | _Deferred
_Request = tuple[Node, dict[int, _Binding], tuple[_Deferred, ...]]


def _visit(
    node: Node,
    bindings: dict[int, _Binding],
    pending: tuple[_Deferred, ...],
    anchor: Tensor,
) -> Generator[_Request, Tensor, Tensor]:
    result_ty = node.ty
    for _ in pending:
        assert result_ty.result is not None
        result_ty = result_ty.result
    _guard(result_ty)

    if node.kind == "App":
        fn, arg = node.children
        # Carry arguments through the application spine before asking for
        # any matrix. A conditional over infinite arrows is only callable.
        return (yield fn, bindings, (_Deferred(arg, bindings), *pending))
    if node.kind == "Var":
        assert node.binder is not None
        binding = bindings[node.binder]
        if isinstance(binding, _Deferred):
            if pending:
                return (yield binding.node, binding.bindings, pending)
            if binding.tensor is None:
                binding.tensor = yield binding.node, binding.bindings, ()
            return binding.tensor
        value = binding
    elif node.kind in ("True", "False"):
        value = anchor.new_tensor([1, 0] if node.kind == "True" else [0, 1])
    elif node.kind in ("Numeral", "Zero"):
        value = encode(
            VNat(int(node.name or "0")), NAT, device=anchor.device, dtype=anchor.dtype
        )
    elif node.kind == "Succ":
        operand = yield node.children[0], bindings, ()
        _guard_nat_size(operand.shape[-1] + 1)
        value = torch.nn.functional.pad(operand, (1, 0))
    elif node.kind == "Iter":
        count, base, step = node.children
        assert node.binder is not None
        _guard(node.ty)  # An iteration state must be materializable.
        weights = yield count, bindings, ()
        state = yield base, bindings, ()
        total = weights[0] * state
        for k in range(1, weights.shape[0]):
            state = yield step, {node.binder: state}, ()
            total = _join(total, weights[k] * state, node.ty)
        value = total
    elif node.kind == "If":
        c, t, f = node.children
        selector = yield c, bindings, ()
        yes = yield t, bindings, pending
        no = yield f, bindings, pending
        return _join(selector[0] * yes, selector[1] * no, result_ty)
    else:
        assert (
            node.kind == "Fun" and node.ty.arg is not None and node.binder is not None
        )
        if pending:
            return (
                yield (
                    node.children[0],
                    {**bindings, node.binder: pending[0]},
                    pending[1:],
                )
            )
        domain = node.ty.arg
        if not dim(node.ty):
            return anchor.new_empty(shape(node.ty))
        columns: list[Tensor] = []
        indices = torch.arange(dim(domain), device=anchor.device)
        for k in range(dim(domain)):
            coordinate = (indices == k).to(anchor.dtype).reshape(shape(domain))
            result = yield node.children[0], {**bindings, node.binder: coordinate}, ()
            columns.append(result.flatten())
        return torch.stack(columns, dim=1)

    ty = node.ty
    for arg in pending:
        assert ty.result is not None
        if arg.tensor is None:
            arg.tensor = yield arg.node, arg.bindings, ()
        ty = ty.result
        value = (value @ arg.tensor.flatten()).reshape(shape(ty))
    return value


def _interpret(root: Node, scope: dict[int, _Binding], anchor: Tensor) -> Tensor:
    # Keep lexical continuations off the Python call stack.
    stack = [_visit(root, scope, (), anchor)]
    value: Tensor | None = None
    while stack:
        term = stack[-1]
        try:
            request = next(term) if value is None else term.send(value)
        except StopIteration as done:
            value = done.value
            stack.pop()
        else:
            stack.append(_visit(*request, anchor))
            value = None
    assert value is not None
    return value


def _guard_nat_size(size: int) -> None:
    if size > 1 << 24:
        raise RumError(
            "R0402",
            f"explicit encoding of Nat needs {size} coordinates, budget is 2^24",
            hint="Use a factored compiled module instead.",
        )


def _capture(root: VClosure, anchor: Tensor) -> dict[int, _Binding]:
    # Captured source closures are also invoked abstractly, not eagerly
    # encoded as matrices. Keep nesting off the call stack for them too.
    env: dict[int, _Binding] = {}
    work = [(root, env)]
    while work:
        closure, bindings = work.pop()
        for i, value in closure.captured:
            if isinstance(value, VClosure):
                children: dict[int, _Binding] = {}
                bindings[i] = _Deferred(value.fn, children)
                work.append((value, children))
            else:
                ty = (
                    Type("Vec", size=len(value.data))
                    if isinstance(value, VVec)
                    else NAT
                    if isinstance(value, VNat)
                    else BOOL
                )
                bindings[i] = encode(
                    value, ty, device=anchor.device, dtype=anchor.dtype
                )
    return env


def _uses_external(root: VClosure) -> bool:
    todo = [root]
    seen: set[int] = set()
    while todo:
        value = todo.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if value.holes:
            nodes = [value.fn]
            while nodes:
                node = nodes.pop()
                if id(node) in seen:
                    continue
                if node.kind == "Extern":
                    return True
                seen.add(id(node))
                nodes.extend(node.children)
        todo.extend(v for _, v in value.captured if isinstance(v, VClosure))
    return False


def _external_columns(fn: VClosure, anchor: Tensor) -> Tensor:
    # A callback consumes values, not tensors. Evaluate it on each input
    # basis; this matrix need not describe its behavior on soft inputs.
    ty = fn.fn.ty
    assert ty.arg is not None and ty.result is not None
    if not dim(ty):
        return anchor.new_empty(shape(ty))
    width = dim(ty.arg)
    columns: list[Tensor] = []
    for i in range(width):
        arg: Value
        if ty.arg == BOOL:
            arg = VTrue() if i == 0 else VFalse()
        elif ty.arg.kind == "Vec":
            arg = VVec(tuple(float(i == k) for k in range(width)))
        else:
            raise RumEvalError(
                f"no source value for the basis of {ty.arg} at an external call",
                "Apply the closure to a concrete function before encoding the result.",
            )
        output = encode(fn(arg), ty.result, device=anchor.device, dtype=anchor.dtype)
        columns.append(output.flatten())
    return torch.stack(columns, dim=1)


def encode(
    v: Value | FiniteMap, ty: Type, *, device: Device, dtype: torch.dtype
) -> Tensor:
    anchor = target(device, dtype)
    _guard(ty)
    if ty == NAT and isinstance(v, VNat):
        _guard_nat_size(v.n + 1)
        return (torch.arange(v.n + 1, device=anchor.device) == v.n).to(
            dtype=anchor.dtype
        )
    if ty == BOOL and isinstance(v, (VTrue, VFalse)):
        return anchor.new_tensor([1, 0] if isinstance(v, VTrue) else [0, 1])
    if isinstance(v, VVec) and ty.kind == "Vec" and len(v.data) == ty.size:
        return anchor.new_tensor(v.data)
    if isinstance(v, FiniteMap) and v.ty == ty and tuple(v.matrix.shape) == shape(ty):
        return v.matrix.to(device=device, dtype=dtype).clone()
    if isinstance(v, VClosure) and v.fn.ty == ty:
        if _uses_external(v):
            return _external_columns(v, anchor)
        return _interpret(v.fn, _capture(v, anchor), anchor)
    raise RumEvalError(f"cannot encode {type(v).__name__} as {ty}")


def decode(t: Tensor, ty: Type, *, atol: float = 0.0) -> Value | FiniteMap:
    if not isfinite(atol) or atol < 0:
        raise RumEvalError(f"invalid decoding tolerance {atol}")
    validate_pair(t.device, t.dtype)
    if ty == NAT:
        if t.ndim != 1 or t.shape[0] < 1:
            raise RumShapeError(
                f"decoding Nat expected one nonempty axis, found {tuple(t.shape)}"
            )
        # Exactly one basis must match (including with a large tolerance).
        near_one = (t - 1).abs() <= atol
        far_zero = ~(t.abs() <= atol)
        mismatches = int(far_zero.sum().item())
        candidates = near_one & (far_zero if mismatches else ~far_zero)
        if mismatches > 1 or int(candidates.sum().item()) != 1:
            raise RumEvalError("expected exactly one matching Nat basis value")
        return VNat(int(candidates.to(torch.int64).argmax().item()))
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
