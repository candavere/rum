"""Core boundary contracts: version checks, determinism, and stub drift."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.rum"))


def _run_python(script: str, *, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_import_time_version_mismatch_raises() -> None:
    script = """
import importlib, sys
import rumc
import rumc._core as core

orig_ver = core.__version__
orig_ir = core.RUM_IR_VERSION

core.__version__ = "9.9.9"
sys.modules.pop("rumc", None)
try:
    importlib.import_module("rumc")
except ImportError as exc:
    assert "9.9.9" in str(exc) and orig_ver in str(exc), str(exc)
else:
    raise AssertionError("expected ImportError for __version__ mismatch")
finally:
    core.__version__ = orig_ver

core.RUM_IR_VERSION = 999
sys.modules.pop("rumc", None)
try:
    importlib.import_module("rumc")
except ImportError as exc:
    assert "999" in str(exc) and str(orig_ir) in str(exc), str(exc)
else:
    raise AssertionError("expected ImportError for RUM_IR_VERSION mismatch")
finally:
    core.RUM_IR_VERSION = orig_ir

importlib.import_module("rumc")
"""
    _run_python(script)


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.name)
def test_cross_process_determinism_d1(example: Path) -> None:
    src = example.read_text(encoding="utf-8")
    script = f"""
import rumc
from rumc.lir import canonical
layout = rumc.make_layout(rumc.check({src!r}))
print(canonical(layout).hex())
print(layout.hash)
"""
    env_a = dict(os.environ, PYTHONHASHSEED="11")
    env_b = dict(os.environ, PYTHONHASHSEED="97")
    out_a = _run_python(script, env=env_a).splitlines()
    out_b = _run_python(script, env=env_b).splitlines()
    assert len(out_a) == 2
    assert out_a == out_b


def test_stub_drift() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_stub_drift.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
