"""Typed linear functions for PyTorch, with a torch-free reference evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _core
from ._certificate import Certificate
from .encode import decode, encode
from .errors import (
    CertificateError,
    RumBoundsError,
    RumDeviceError,
    RumError,
    RumEvalError,
    RumLinkError,
    RumModeError,
    RumShapeError,
)
from .evaluate import Value, VClosure, VFalse, VNat, VTrue, VVec, evaluate
from .frontend import (
    BOOL,
    NAT,
    Diagnostic,
    HoleSpec,
    IrViolation,
    Node,
    Program,
    Type,
    TypedProgram,
    check,
    parse,
    pretty,
    verify_tir,
)
from .normalize import multilinear_slots, normalize

__version__ = "0.1.0.dev0"
_EXPECTED_IR_VERSION = 1

if _core.__version__ != __version__:
    raise ImportError(
        f"rumc version mismatch: Python package is {__version__!r}, "
        f"rumc._core is {_core.__version__!r}"
    )
if _core.RUM_IR_VERSION != _EXPECTED_IR_VERSION:
    raise ImportError(
        f"rumc IR version mismatch: Python package expects {_EXPECTED_IR_VERSION}, "
        f"rumc._core has {_core.RUM_IR_VERSION}"
    )

if TYPE_CHECKING:
    from ._store import BufferStore
    from .linker import LinkedModule, link
    from .lir import make_layout, verify_lir
    from .module import CompiledModule, compile

__all__ = [
    "BOOL",
    "NAT",
    "BufferStore",
    "Certificate",
    "CertificateError",
    "CompiledModule",
    "Diagnostic",
    "HoleSpec",
    "IrViolation",
    "LinkedModule",
    "Node",
    "Program",
    "RumBoundsError",
    "RumDeviceError",
    "RumError",
    "RumEvalError",
    "RumLinkError",
    "RumModeError",
    "RumShapeError",
    "Type",
    "TypedProgram",
    "VClosure",
    "VFalse",
    "VNat",
    "VTrue",
    "VVec",
    "Value",
    "check",
    "compile",
    "decode",
    "encode",
    "evaluate",
    "link",
    "make_layout",
    "multilinear_slots",
    "normalize",
    "parse",
    "pretty",
    "verify_lir",
    "verify_tir",
]


def __getattr__(name: str) -> Any:
    if name in ("CompiledModule", "compile"):
        from .module import CompiledModule, compile

        globals().update(CompiledModule=CompiledModule, compile=compile)
    elif name in ("link", "LinkedModule"):
        from .linker import LinkedModule, link

        globals().update(link=link, LinkedModule=LinkedModule)
    elif name == "BufferStore":
        from ._store import BufferStore

        globals()["BufferStore"] = BufferStore
    elif name in ("make_layout", "verify_lir"):
        from .lir import make_layout, verify_lir

        globals().update(make_layout=make_layout, verify_lir=verify_lir)
    else:
        raise AttributeError(f"module 'rumc' has no attribute {name!r}")
    return globals()[name]
