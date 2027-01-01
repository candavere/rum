"""Run each applicable check, recording the command, status and duration."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
CUDA_PROBE = """import sys
import tempfile
import torch
if not torch.cuda.is_available():
    sys.exit("CUDA checks require a CUDA-enabled PyTorch build and an available device")
print(torch.__version__, torch.version.cuda)
torch.ones(2, device="cuda", dtype=torch.float32).sum().item()
"""


def commands(target: str, formal: list[str] | None = None) -> list[list[str]]:
    checks: list[list[str]] = []
    if target == "cuda":
        checks.extend(
            [
                [PYTHON, "-c", CUDA_PROBE],
            ]
        )
    checks.extend(
        [
            [PYTHON, "-m", "ruff", "check", "--no-cache", "python", "tests", "tools"],
            [PYTHON, "-m", "pyright", "--pythonpath", PYTHON],
            ["bash", "-c", "cd lean && lake --wfail build rumlean"],
            [PYTHON, "-m", "pytest", "-q", "--ignore=tests/test_cuda.py"],
        ]
    )
    if formal is not None:
        checks.append(formal)
    checks.append([PYTHON, "tools/run_mutants.py"])
    if target == "cuda":
        checks.append([PYTHON, "-m", "pytest", "-q", "tests/test_cuda.py"])
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument(
        "--tlc-jar", type=Path, help="Local TLC 1.7.4 jar (or RUM_TLC_JAR)"
    )
    parser.add_argument(
        "--tlc-full", action="store_true", help="Also check without symmetry"
    )
    args = parser.parse_args()
    target: str = args.target
    path = args.results or ROOT / "results" / (target + ".jsonl")
    configured = os.environ.get("RUM_TLC_JAR")
    jar = args.tlc_jar or (Path(configured) if configured else None)
    if jar is None and (target == "cuda" or args.tlc_full):
        parser.error("formally checking the linker requires --tlc-jar or RUM_TLC_JAR")
    path.parent.mkdir(parents=True, exist_ok=True)
    formal = None
    evidence = None
    if jar is not None:
        jar = jar.resolve()
        if not jar.is_file():
            parser.error("the local TLC jar is not a file")
        evidence = (
            Path(tempfile.mkdtemp(prefix="tlc-", dir=path.parent.resolve())) / "checks"
        )
        formal = [PYTHON, "tools/run_tlc.py", "--jar", str(jar), "--out", str(evidence)]
        if args.tlc_full:
            formal.append("--full")
    env = dict(os.environ, RUM_REQUIRE_CUDA="1" if target == "cuda" else "0")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "target": target,
                    "formal_scope": ("full" if args.tlc_full else "default")
                    if formal
                    else "not-requested",
                    "formal_evidence": str(evidence) if evidence else None,
                }
            )
            + "\n"
        )
        for cmd in commands(target, formal):
            print(f"+ {cmd!r}", flush=True)
            start = time.monotonic()
            try:
                status = subprocess.run(cmd, env=env, cwd=ROOT, check=False).returncode
            except OSError as exc:
                print(str(exc), file=sys.stderr)
                status = 127
            elapsed = round(time.monotonic() - start, 3)
            stream.write(
                json.dumps({"command": cmd, "exit": status, "seconds": elapsed}) + "\n"
            )
            stream.flush()
            if status:
                return status if status > 0 else 128 - status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
