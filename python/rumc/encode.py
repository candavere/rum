"""Tensor conversions, loaded only for users of the tensor interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .evaluate import Value
from .frontend import Type

if TYPE_CHECKING:
    import torch

    from ._encode import FiniteMap


def encode(
    v: Value | FiniteMap, ty: Type, *, device: torch.device | str, dtype: torch.dtype
) -> torch.Tensor:
    """Encode a discrete rum value in output-first coordinates."""
    from ._encode import encode as convert

    return convert(v, ty, device=device, dtype=dtype)


def decode(t: torch.Tensor, ty: Type, *, atol: float = 0.0) -> Value | FiniteMap:
    """Decode a basis value, rejecting a vector with no discrete interpretation."""
    from ._encode import decode as convert

    return convert(t, ty, atol=atol)
