"""Run the five Kani planted-bug mutants against real rumc-core code in temp copies."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_MEM_KB = 4 * 1024 * 1024


@dataclass(frozen=True)
class KaniMutant:
    name: str
    target: str
    old: str
    new: str
    harness: str
    diff_summary: str
    expected_check_substr: str


MUTANTS: tuple[KaniMutant, ...] = (
    KaniMutant(
        name="dim_fun_uses_sum",
        target="crates/rumc-core/src/types.rs",
        old=(
            "fn mul_dim(acc: u64, factor: u64) -> Result<u64, RumError> {\n"
            "    acc.checked_mul(factor)\n"
            '        .ok_or_else(|| RumError::layout("R0401", "dimension exceeds u64", "Factor the type."))\n'
            "}"
        ),
        new=(
            "fn mul_dim(acc: u64, factor: u64) -> Result<u64, RumError> {\n"
            "    acc.checked_add(factor)\n"
            '        .ok_or_else(|| RumError::layout("R0401", "dimension exceeds u64", "Factor the type."))\n'
            "}"
        ),
        harness="verify_dim_fun_product",
        diff_summary="replace checked_mul with checked_add in mul_dim",
        expected_check_substr="assertion failed",
    ),
    KaniMutant(
        name="unchecked_mul",
        target="crates/rumc-core/src/types.rs",
        old=(
            "fn mul_dim(acc: u64, factor: u64) -> Result<u64, RumError> {\n"
            "    acc.checked_mul(factor)\n"
            '        .ok_or_else(|| RumError::layout("R0401", "dimension exceeds u64", "Factor the type."))\n'
            "}"
        ),
        new=(
            "fn mul_dim(acc: u64, factor: u64) -> Result<u64, RumError> {\n"
            "    Ok(acc * factor)\n"
            "}"
        ),
        harness="verify_dim_fun_overflow",
        diff_summary="replace checked_mul with unchecked multiplication in mul_dim",
        expected_check_substr="overflow",
    ),
    KaniMutant(
        name="numel_off_by_one",
        target="crates/rumc-core/src/types.rs",
        old=(
            "pub fn checked_prod_u64(shape: &[i64]) -> Result<u64, RumError> {\n"
            "    let mut acc: u64 = 1;\n"
            "    for &d in shape {\n"
            "        let ud = u64::try_from(d).map_err(|_| {\n"
            '            RumError::layout("R0401", "negative dimension in shape", "Factor the type.")\n'
            "        })?;\n"
            "        acc = acc.checked_mul(ud).ok_or_else(|| {\n"
            '            RumError::layout("R0401", "shape product exceeds u64", "Factor the type.")\n'
            "        })?;\n"
            "    }\n"
            "    Ok(acc)\n"
            "}"
        ),
        new=(
            "pub fn checked_prod_u64(shape: &[i64]) -> Result<u64, RumError> {\n"
            "    let mut acc: u64 = 1;\n"
            "    for &d in shape {\n"
            "        let ud = u64::try_from(d).map_err(|_| {\n"
            '            RumError::layout("R0401", "negative dimension in shape", "Factor the type.")\n'
            "        })?;\n"
            "        acc = acc.checked_mul(ud).ok_or_else(|| {\n"
            '            RumError::layout("R0401", "shape product exceeds u64", "Factor the type.")\n'
            "        })?;\n"
            "    }\n"
            "    Ok(acc.saturating_add(1))\n"
            "}"
        ),
        harness="verify_eval_dim_buffer_numel",
        diff_summary="add off-by-one +1 to checked_prod_u64 return value",
        expected_check_substr="assertion failed",
    ),
    KaniMutant(
        name="parse_panics_empty",
        target="crates/rumc-core/src/parse.rs",
        old=(
            "pub fn parse(source: &str, filename: &str) -> Result<Program, RumError> {\n"
            "    if source.is_empty() {\n"
            "        return Err(RumError::diagnostic(\n"
            '            "R0002",\n'
            '            "expected def, found end of input",\n'
            "            Span::new(filename, 0, 0),\n"
            '            "Supply def here.",\n'
            "        ));\n"
            "    }"
        ),
        new=(
            "pub fn parse(source: &str, filename: &str) -> Result<Program, RumError> {\n"
            "    if source.is_empty() {\n"
            '        panic!("empty input");\n'
            "    }"
        ),
        harness="verify_parse_empty_never_panics",
        diff_summary="panic on empty input in parse()",
        expected_check_substr="empty input",
    ),
    KaniMutant(
        name="plan_breaks_topo",
        target="crates/rumc-core/src/layout.rs",
        old=(
            "pub fn identity_plan_args() -> [i64; 1] {\n"
            "    [0]\n"
            "}"
        ),
        new=(
            "pub fn identity_plan_args() -> [i64; 1] {\n"
            "    [1]\n"
            "}"
        ),
        harness="verify_bounded_layout_and_topo",
        diff_summary="emit self-referential op index 1 instead of 0 in identity_plan_args",
        expected_check_substr="assertion failed",
    ),
)


def _mem_available_kb() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return MIN_MEM_KB
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1])
    return MIN_MEM_KB


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    return {n for n in names if n in {"target", "fuzz"}}


def _copy_workspace(dest: Path) -> None:
    shutil.copy2(ROOT / "Cargo.toml", dest / "Cargo.toml")
    shutil.copy2(ROOT / "Cargo.lock", dest / "Cargo.lock")
    shutil.copytree(ROOT / "crates" / "rumc-core", dest / "crates" / "rumc-core", ignore=_ignore_copy)
    shutil.copytree(ROOT / "crates" / "rumc-py", dest / "crates" / "rumc-py", ignore=_ignore_copy)


def _apply_patch(dest: Path, mutant: KaniMutant) -> None:
    path = dest / mutant.target
    text = path.read_text(encoding="utf-8")
    count = text.count(mutant.old)
    if count != 1:
        raise RuntimeError(f"{mutant.name}: expected 1 patch match in {mutant.target}, found {count}")
    path.write_text(text.replace(mutant.old, mutant.new, 1), encoding="utf-8")


def _extract_failed_check(output: str) -> str | None:
    for line in output.splitlines():
        if line.startswith("Failed Checks:"):
            return line.split(":", 1)[1].strip()
    m = re.search(r"Description:\s*\"([^\"]+)\"", output)
    return m.group(1) if m else None


def _run_one(mutant: KaniMutant, shared_target: Path) -> bool:
    avail = _mem_available_kb()
    if avail < MIN_MEM_KB:
        print(f"mutant={mutant.name} STATUS=ABORTED reason='MemAvailable {avail} kB < 4 GB'")
        return False

    with tempfile.TemporaryDirectory(prefix=f"rum-kani-mutant-{mutant.name}-") as tmp:
        ws = Path(tmp)
        _copy_workspace(ws)
        _apply_patch(ws, mutant)

        env = os.environ.copy()
        env["CARGO_BUILD_JOBS"] = "8"
        env["CARGO_TARGET_DIR"] = str(shared_target)

        proc = subprocess.run(
            [
                "cargo",
                "kani",
                "-p",
                "rumc",
                "--harness",
                mutant.harness,
                "--output-format",
                "terse",
                "--target-dir",
                str(shared_target),
            ],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")

        if "error[E" in out or "could not compile" in out or "internal compiler error" in out:
            print(f"mutant={mutant.name} target={mutant.target} STATUS=ERROR reason='compile/ICE failure'")
            print(out[-2000:])
            return False
        if "CBMC timed out" in out or "out of memory" in out.lower():
            print(f"mutant={mutant.name} target={mutant.target} STATUS=ERROR reason='timeout/OOM'")
            return False
        if "VERIFICATION:- FAILED" not in out:
            print(f"mutant={mutant.name} target={mutant.target} harness={mutant.harness} STATUS=SURVIVED")
            return False

        failed_check = _extract_failed_check(out) or ""
        if "unwinding assertion" in failed_check.lower():
            print(
                f"mutant={mutant.name} target={mutant.target} harness={mutant.harness} "
                f"failed_check='{failed_check}' STATUS=ERROR reason='unwinding failure'"
            )
            return False
        if mutant.expected_check_substr.lower() not in failed_check.lower():
            print(
                f"mutant={mutant.name} target={mutant.target} harness={mutant.harness} "
                f"failed_check='{failed_check}' STATUS=ERROR reason='unexpected check'"
            )
            return False

        print(
            f"mutant={mutant.name} target={mutant.target} diff_summary='{mutant.diff_summary}' "
            f"harness={mutant.harness} failed_check='{failed_check}' STATUS=KILLED"
        )
        return True


def main() -> int:
    killed = 0
    with tempfile.TemporaryDirectory(prefix="rum-kani-target-") as target_tmp:
        shared_target = Path(target_tmp)
        for mutant in MUTANTS:
            if _run_one(mutant, shared_target):
                killed += 1
    print(f"{killed}/{len(MUTANTS)} KILLED")
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main())
