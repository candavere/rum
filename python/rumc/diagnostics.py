"""Identify graph breaks in individual neural components."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn

from .errors import RumLinkError
from .linker import LinkedModule, probe_width
from .module import CompiledModule


def _trace(module: nn.Module, args: tuple[Tensor, ...]) -> None:
    # Full graph capture is the property under test, not a particular
    # code-generation backend. Force execution: torch.compile is lazy.
    traced = torch.compile(module, fullgraph=True, backend="eager")  # pyright: ignore[reportUnknownMemberType]
    traced(*args)


def check_compile(module: CompiledModule | LinkedModule, *args: Tensor) -> None:
    """Check eval-mode full graph capture, naming an untraceable hole.

    Pass representative inputs to check a particular batch or Nat support.
    Otherwise use a small batch matching the module's signature.
    """
    candidate = deepcopy(module).eval()
    compiled = candidate.compiled if isinstance(candidate, LinkedModule) else candidate
    anchor = compiled.target
    if isinstance(candidate, LinkedModule):
        for spec in compiled.layout.holes:
            x = anchor.new_zeros((2, probe_width(spec.in_type)))
            try:
                _trace(candidate.holes[spec.name], (x,))
            except Exception as exc:
                raise RumLinkError(
                    f"hole {spec.name} breaks torch.compile(fullgraph=True): {exc}",
                    "Remove graph breaks from the named module and check it again.",
                ) from exc
    if not args:
        args = tuple(
            anchor.new_zeros(
                (2, min(2, compiled.max_nat_support))
                if slot.shape == (-1,)
                else (2, *slot.shape)
            )
            for slot in compiled.signature.inputs
        )
    _trace(candidate, args)
