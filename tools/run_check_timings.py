"""Run and time the full local check."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from run_checks import commands

ROOT = Path(__file__).resolve().parents[1]
TARGET_SECONDS = 1200
MIN_MEM_KB = 4 * 1024 * 1024
PYTHON = sys.executable


def _checks(formal: list[str], jobs: str) -> list[tuple[str, list[str]]]:
    probe, lint, types, lean_oracle, cpu, tlc, python_mutants, cuda = commands("cuda", formal)
    return [
        ("cargo_fmt", ["cargo", "fmt", "--check"]),
        (
            "cargo_clippy",
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ),
        ("cargo_test", ["cargo", "test", "--workspace"]),
        ("cargo_deny", ["cargo", "deny", "check"]),
        ("kani", ["cargo", "kani", "-p", "rumc", "--output-format", "terse"]),
        ("stub_drift", [PYTHON, "tools/check_stub_drift.py"]),
        (
            "schema_drift",
            [
                "bash",
                "-c",
                "set -o pipefail; cargo run --quiet -p rumc --bin emit_schema | diff -u schema/rum-ir.schema.json -",
            ],
        ),
        ("ruff", [*lint, "benches"]),
        ("pyright", types),
        (
            "extension",
            [
                "maturin",
                "develop",
                "--skip-install",
                "--offline",
                "--locked",
                "-j",
                jobs,
                "-m",
                "crates/rumc-py/Cargo.toml",
            ],
        ),
        ("cuda_probe", probe),
        ("lean_oracle", lean_oracle),
        ("pytest_cpu", cpu),
        ("lean_build", ["bash", "-c", "cd lean && lake --wfail build Rum"]),
        ("check_statements", ["python3", "tools/check_statements.py"]),
        (
            "check_axioms",
            ["bash", "-c", "cd lean && lake env lean -j 1 -DwarningAsError=true Statements.lean"],
        ),
        ("lean_diff", [PYTHON, "tools/check_lean_diff.py"]),
        ("tlc", tlc),
        ("python_mutants", python_mutants),
        ("kani_mutants", [PYTHON, "tools/run_kani_mutants.py"]),
        ("smt_mutants", [PYTHON, "tools/run_smt_mutants.py"]),
        ("rust_frontend_mutants", [PYTHON, "tools/run_rust_frontend_mutants.py"]),
        ("lean_mutants", ["bash", "tools/run_lean_mutants.sh"]),
        ("pytest_cuda", cuda),
        (
            "benches_check",
            [
                PYTHON,
                "benches/run_benches.py",
                "--mode",
                "check",
                "--reps",
                "30",
                "--warmup",
                "5",
                "--out",
                str(ROOT / "results" / "benches.json"),
            ],
        ),
    ]


def _mem_available_kb() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


def _pinned_axioms(output: str) -> bool:
    names = {
        "compile_correct_a",
        "compile_correct_b",
        "compile_multilinear",
        "compile_linking",
        "plan_replay_sound",
    }
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    reports = re.findall(
        r"^'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$",
        output,
        re.MULTILINE,
    )
    return (
        len(reports) == len(names)
        and {name.removeprefix("Rum.") for name, _ in reports} == {f"{name}_pinned" for name in names}
        and all(
            {axiom.strip() for axiom in axioms.split(",") if axiom.strip()} <= allowed
            for _, axioms in reports
        )
    )


def _run(name: str, cmd: list[str], env: dict[str, str], results: Path) -> int:
    try:
        if name == "check_axioms":
            proc = subprocess.run(
                cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=False
            )
            output = proc.stdout + proc.stderr
            (results / "axioms.log").write_text(output, encoding="utf-8")
            print(output, end="")
            if proc.returncode:
                return proc.returncode
            if not _pinned_axioms(output):
                print(
                    "Pinned axiom report missing, duplicated or outside the allowlist.",
                    file=sys.stderr,
                )
                return 1
            return 0
        return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 127


def main() -> int:
    jobs = os.environ.get("CARGO_BUILD_JOBS", "8")
    if len(jobs) != 1 or jobs not in "12345678":
        print("CARGO_BUILD_JOBS must be an integer from 1 to 8", file=sys.stderr)
        return 2
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    out_path = results / "check-timings.json"
    run_dir = Path(tempfile.mkdtemp(prefix="check-", dir=results))
    env = dict(os.environ, CARGO_BUILD_JOBS=jobs, RUM_REQUIRE_CUDA="1")
    env.update(RUM_PROFILE="ci", RUM_SMT_SIZE="7")
    rows: list[dict[str, object]] = []
    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_total = time.monotonic()

    def record(status: int | None) -> float:
        total = round(time.monotonic() - t_total, 3)
        payload = {
            "schedule": "just_check",
            "utc_timestamp": started,
            "target_seconds": TARGET_SECONDS,
            "total_seconds": total,
            "within_target": total <= TARGET_SECONDS,
            "exit": 2 if status == 0 and total > TARGET_SECONDS else status,
            "checks": rows,
        }
        data = json.dumps(payload, indent=2) + "\n"
        (run_dir / out_path.name).write_text(data, encoding="utf-8")
        out_path.write_text(data, encoding="utf-8")
        return total

    record(None)
    configured = env.get("RUM_TLC_JAR")
    jar = Path(configured).resolve() if configured else None
    if jar is None or not jar.is_file():
        print("Set RUM_TLC_JAR to the local pinned TLC 1.7.4 jar.", file=sys.stderr)
        record(2)
        return 2
    formal = [PYTHON, "tools/run_tlc.py", "--jar", str(jar), "--out", str(run_dir / "tlc")]
    for name, cmd in _checks(formal, jobs):
        avail = _mem_available_kb()
        if avail < MIN_MEM_KB:
            print(f"ABORT before {name}: MemAvailable={avail} kB < 4 GB", file=sys.stderr)
            record(2)
            return 2
        t0 = time.monotonic()
        rc = _run(name, cmd, env, run_dir)
        rc = rc if rc >= 0 else 128 - rc
        elapsed = round(time.monotonic() - t0, 3)
        rows.append({"check": name, "command": cmd, "exit": rc, "seconds": elapsed})
        print(f"CHECK {name:<24} exit={rc} seconds={elapsed:.3f}", flush=True)
        total = record(rc if rc else None)
        if rc:
            return rc
        if total > TARGET_SECONDS:
            print(f"Review checks against the {TARGET_SECONDS}s pre-push budget.", file=sys.stderr)
            record(2)
            return 2
    total = record(0)
    print(f"TOTAL_SECONDS={total:.3f} TARGET_SECONDS={TARGET_SECONDS} WITHIN_TARGET={total <= TARGET_SECONDS}")
    return 0 if total <= TARGET_SECONDS else 2


if __name__ == "__main__":
    raise SystemExit(main())
