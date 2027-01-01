"""Apply one planted change at a time in a private copy with a green baseline."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def oracle(directory: Path, name: str, *, changed: bool) -> None:
    env = dict(
        os.environ, PYTHONPATH=str(directory / "python"), PYTHONDONTWRITEBYTECODE="1"
    )
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", name]
    result = subprocess.run(
        cmd,
        cwd=directory,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    wanted = 1 if changed else 0
    # A syntax error, infrastructure failure or skip is not a kill.
    if result.returncode != wanted or (
        changed
        and (
            f"FAILED {name}" not in result.stdout
            or (
                "AssertionError" not in result.stdout and "assert " not in result.stdout
            )
        )
    ):
        raise RuntimeError(
            f"{name} returned {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )


def mutate(source: bytes, replacements: list[dict[str, str]]) -> bytes:
    if not replacements:
        raise ValueError("missing replacements")
    result = source
    for replacement in replacements:
        before = replacement["before"].encode()
        after = replacement["after"].encode()
        if not before or before == after or result.count(before) != 1:
            raise ValueError("replacement must match exactly once and change the text")
        result = result.replace(before, after, 1)
    if result == source:
        raise ValueError("mutation did not change the source")
    return result


def main() -> None:
    rows = tomllib.loads((ROOT / "mutants/registry.toml").read_text())["mutant"]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("expected unique, nonempty mutation registry")
    with tempfile.TemporaryDirectory(prefix="rum-") as working:
        work = Path(working)
        for folder in ("tests", "python", "benches"):
            shutil.copytree(
                ROOT / folder,
                work / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.egg-info", ".hypothesis"
                ),
            )
        (work / "tools").mkdir()
        for filename in (
            "verify_mutants.py",
            "run_weekly.sh",
            "run_checks.py",
            "run_kani_mutants.py",
            "run_rust_frontend_mutants.py",
            "run_smt_mutants.py",
            "run_check_timings.py",
            "run_lean_mutants.sh",
        ):
            shutil.copy2(ROOT / "tools" / filename, work / "tools" / filename)
        shutil.copy2(ROOT / "pyproject.toml", work / "pyproject.toml")
        shutil.copy2(ROOT / "justfile", work / "justfile")
        oracle(work, "tests/test_oracles.py", changed=False)
        oracle(work, "tests/test_verify_mutants.py", changed=False)
        oracle(work, "tests/test_benchmarks.py", changed=False)
        oracle(work, "tests/test_checker_formal.py", changed=False)
        for row in rows:
            start = time.monotonic()
            target = work / row["target"]
            before = target.read_bytes()
            changed = mutate(before, row["replacements"])
            target.write_bytes(changed)
            oracle(work, row["killed_by"], changed=True)
            target.write_bytes(before)
            print(f"{row['id']} killed in {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
