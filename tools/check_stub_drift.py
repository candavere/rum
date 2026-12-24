#!/usr/bin/env python3
"""Verify python/rumc/_core.pyi matches the stubs generated from crates/rumc-py."""

from __future__ import annotations

import difflib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "python" / "rumc" / "_core.pyi"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "_core.pyi"
        proc = subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "-p",
                "rumc-py",
                "--bin",
                "stub_gen",
                "--",
                "--out",
                str(out_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr or proc.stdout)
            return proc.returncode
        expected = out_path.read_text(encoding="utf-8")
    actual = TARGET.read_text(encoding="utf-8")
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                actual.splitlines(keepends=True),
                expected.splitlines(keepends=True),
                fromfile=str(TARGET.relative_to(ROOT)),
                tofile="generated/_core.pyi",
            )
        )
        sys.stderr.write(diff)
        sys.stderr.write("stub drift detected; regenerate python/rumc/_core.pyi\n")
        return 1
    print("stub drift check: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
