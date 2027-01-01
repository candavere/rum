"""Command-line interface for checking, inspecting and executing rum files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import torch

from . import __version__, check, parse, pretty, verify_tir
from .errors import RumError, RumShapeError


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="rumc", description=__doc__)
    parser.add_argument("--version", action="version", version=f"rumc {__version__}")
    modes = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("check", "type-check the source and verify the typed representation"),
        ("format", "print the source in canonical syntax"),
        ("lir", "inspect the layout of the compiled module"),
        ("certify", "report the compiled hash and evidence"),
        ("run", "run the compiled module on positional JSON inputs"),
    ):
        sub = modes.add_parser(command, help=help_text)
        sub.add_argument("source", type=Path)
        if command in {"run", "lir", "certify"}:
            sub.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
            sub.add_argument(
                "--dtype", choices=("float32", "float64"), default="float32"
            )
        if command == "run":
            sub.add_argument(
                "inputs",
                nargs="*",
                help="true, false, a natural number, or a numeric JSON tensor",
            )
    return parser.parse_args(argv)


def _numbers(x: object) -> bool:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return math.isfinite(float(x))
    return (
        isinstance(x, list)
        and bool(cast(list[object], x))
        and all(_numbers(item) for item in cast(list[object], x))
    )


def _input(
    text: str,
    index: int,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    natural: bool = False,
) -> torch.Tensor:
    import torch

    value = json.loads(text)
    if natural and type(value) is int:
        if not 0 <= value < 4096:
            raise RumShapeError(
                f"slot {index} Nat input {value} is outside 0..4095",
                "Use a nonnegative natural within the default support budget.",
            )
        return (torch.arange(value + 1, device=device) == value).to(dtype)
    if isinstance(value, bool) and not natural:
        value = [1, 0] if value else [0, 1]
    if not isinstance(value, list) or not _numbers(cast(list[object], value)):
        raise ValueError(
            f"input {index}: expected true, false or a finite numeric array"
        )
    tensor = torch.tensor(value, dtype=dtype, device=device)
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"input {index}: value outside the range of {dtype}")
    return tensor


def main(argv: list[str] | None = None) -> int:
    opts = _parse_args(argv)
    try:
        program = parse(
            opts.source.read_text(encoding="utf-8"), filename=str(opts.source)
        )
        if opts.command == "format":
            print(pretty(program).rstrip())
            return 0
        typed = check(program)
        verify_tir(typed)
        if opts.command == "check":
            print(f"{typed.name}: {typed.ty}")
            return 0

        import torch

        from .module import compile

        dtype = torch.float32 if opts.dtype == "float32" else torch.float64
        model = compile(typed, device=opts.device, dtype=dtype)
        if opts.command == "lir":
            print(model.lir())
            return 0
        if opts.command == "certify":
            print(json.dumps(model.certify(), allow_nan=False))
            return 0
        values = [
            _input(
                s,
                i,
                device=opts.device,
                dtype=dtype,
                natural=i < len(model.signature.inputs)
                and model.signature.inputs[i].ty.kind == "Nat",
            )
            for i, s in enumerate(opts.inputs)
        ]
        with torch.no_grad():
            result = model(*values)
        print(json.dumps(result.detach().cpu().tolist(), allow_nan=False))
        return 0
    except (
        RumError,
        OSError,
        ValueError,
        OverflowError,
        RecursionError,
        RuntimeError,
    ) as exc:
        print(f"rumc: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
