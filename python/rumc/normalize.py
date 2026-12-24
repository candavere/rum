"""Thin wrappers delegating normalization and input analysis to rumc._core."""

from __future__ import annotations

from . import _core
from .frontend import TypedProgram, verify_tir_fragment

_DEFAULT_VERIFY = verify_tir_fragment


def normalize(
    program: TypedProgram,
    *,
    max_plan_ops: int = 1 << 20,
    max_dense_elems: int = 1 << 24,
) -> TypedProgram:
    hook = None if verify_tir_fragment is _DEFAULT_VERIFY else verify_tir_fragment
    return _core.normalize(
        program,
        max_plan_ops=max_plan_ops,
        max_dense_elems=max_dense_elems,
        on_verify=hook,
    )


def expose_inputs(program: TypedProgram) -> TypedProgram:
    return _core.expose_inputs(program)


def multilinear_slots(program: TypedProgram) -> tuple[int, ...]:
    return _core.multilinear_slots(program)
