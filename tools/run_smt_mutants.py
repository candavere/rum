#!/usr/bin/env python3
"""Run the 6 Z3/checker mutants against isolated copies of rumc-core."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Mutant:
    name: str
    target: str
    diff_summary: str
    killing_test: str
    replacements: tuple[tuple[str, str, str], ...]
    probe_src: str
    probe_term: str
    probe_params: str


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        name="contraction_accepted",
        target="crates/rumc-core/src/check.rs",
        diff_summary="skip condition-vs-branch R0201 overlap check in If",
        killing_test="z3_agreement:contraction_in_if",
        replacements=(
            (
                "crates/rumc-core/src/check.rs",
                """                    for branch_uses in [&left_uses, &right_uses] {
                        if let Some((key, sp)) = first_overlap(&pred_uses, branch_uses) {""",
                """                    for branch_uses in [&left_uses, &right_uses] {
                        if false {
                            if let Some((key, sp)) = first_overlap(&pred_uses, branch_uses) {""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                """                                vec![prev],
                            ));
                        }
                    }""",
                """                                vec![prev],
                            ));
                        }
                        }
                    }""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : Bool -> Bool = fun x: Bool. if x then x else x",
        probe_term='("if", ("var", "x"), ("var", "x"), ("var", "x"))',
        probe_params='(("x", ("Bool",)),)',
    ),
    Mutant(
        name="weakening_accepted",
        target="crates/rumc-core/src/check.rs",
        diff_summary="skip unused-binder R0202 check in Fun",
        killing_test="z3_agreement:weakening_in_fun",
        replacements=(
            (
                "crates/rumc-core/src/check.rs",
                """                    if !body_uses.contains_key(&b.id) {
                        let vname = expr.name.as_deref().unwrap_or("");
                        return Err(RumError::diagnostic(
                            "R0202",
                            crate::diag::diag_msg!("unused variable {vname}"),
                            b.span.clone(),
                            crate::diag::diag_msg!(
                                "Use {vname} exactly once in the body, or remove the binder."
                            ),
                        ));
                    }""",
                """                    if false && !body_uses.contains_key(&b.id) {
                        let vname = expr.name.as_deref().unwrap_or("");
                        return Err(RumError::diagnostic(
                            "R0202",
                            crate::diag::diag_msg!("unused variable {vname}"),
                            b.span.clone(),
                            crate::diag::diag_msg!(
                                "Use {vname} exactly once in the body, or remove the binder."
                            ),
                        ));
                    }""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : Bool -> Bool = fun x: Bool. true",
        probe_term='("fun", "x", ("Bool",), ("true",))',
        probe_params="()",
    ),
    Mutant(
        name="if_merges_leftovers",
        target="crates/rumc-core/src/check.rs",
        diff_summary="merge If branch leftovers instead of raising R0205 (M6)",
        killing_test="z3_agreement:if_branch_mismatch",
        replacements=(
            (
                "crates/rumc-core/src/check.rs",
                "                    if !diff.is_empty() {",
                "                    if false && !diff.is_empty() {",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "                    pred_uses.extend(left_uses);",
                "                    pred_uses.extend(left_uses);\n                    pred_uses.extend(right_uses);",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : Bool -> Bool = fun x: Bool. if true then x else false",
        probe_term='("if", ("true",), ("var", "x"), ("false",))',
        probe_params='(("x", ("Bool",)),)',
    ),
    Mutant(
        name="iter_body_captures_outer",
        target="crates/rumc-core/src/check.rs",
        diff_summary="allow outer linear variable capture in Iter step body (M4)",
        killing_test="z3_agreement:iter_capture",
        replacements=(
            (
                "crates/rumc-core/src/check.rs",
                "                    if let Some((key, sp)) = first_capture {",
                "                    if false { if let Some((key, sp)) = first_capture {",
            ),
            (
                "crates/rumc-core/src/check.rs",
                """                            vec![b.span.clone()],
                        ));
                    }""",
                """                            vec![b.span.clone()],
                        ));
                    } }""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : Nat -> Bool -> Bool = fun n: Nat. fun z: Bool. iter n { zero => z ; succ y => if y then z else z }",
        probe_term='("iter", ("var", "n"), ("var", "z"), "y", ("if", ("var", "y"), ("var", "z"), ("var", "z")))',
        probe_params='(("n", ("Nat",)), ("z", ("Bool",)))',
    ),
    Mutant(
        name="shadowing_allowed",
        target="crates/rumc-core/src/resolve.rs",
        diff_summary="allow binder shadowing by skipping R0102 check (M5)",
        killing_test="z3_agreement:shadow_binder",
        replacements=(
            (
                "crates/rumc-core/src/resolve.rs",
                "    let mut scope: SmallMap<&'a str, Binding> = SmallMap::new();",
                "    let mut scope: SmallMap<&'a str, Vec<Binding>> = SmallMap::new();",
            ),
            (
                "crates/rumc-core/src/resolve.rs",
                """                let binding = if matches!(expr.kind.as_str(), "Fun" | "Iter") {
                    scope.remove(name)
                } else {
                    scope.get(name).cloned()
                };""",
                """                let binding = if matches!(expr.kind.as_str(), "Fun" | "Iter") {
                    scope.get_mut(name).and_then(|v| v.pop())
                } else {
                    scope.get(name).and_then(|v| v.last().cloned())
                };""",
            ),
            (
                "crates/rumc-core/src/resolve.rs",
                """                    if let Some(prev) = scope.get(name) {
                        return Err(RumError::diagnostic_with_related(
                            "R0102",
                            crate::diag::diag_msg!("shadowed binder {name}"),
                            site.clone(),
                            "Rename the inner binder and its uses.",
                            vec![prev.span.clone()],
                        ));
                    }""",
                "                    let _ = scope.get(name);",
            ),
            (
                "crates/rumc-core/src/resolve.rs",
                "                    scope.insert(name, binding.clone());",
                "                    scope.entry(name).or_insert_with(Vec::new).push(binding.clone());",
            ),
            (
                "crates/rumc-core/src/resolve.rs",
                """                } else if expr.kind == "Var" && !scope.contains_key(name) {""",
                """                } else if expr.kind == "Var" && scope.get(name).map(|v| v.is_empty()).unwrap_or(true) {""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : Bool = (fun y: Bool. (fun f: Bool -> Bool. f y) (fun y: Bool. y)) true",
        probe_term='("app", ("fun", "y", ("Bool",), ("app", ("fun", "f", ("Fun", ("Bool",), ("Bool",)), ("app", ("var", "f"), ("var", "y"))), ("fun", "y", ("Bool",), ("var", "y")))), ("true",))',
        probe_params="()",
    ),
    Mutant(
        name="app_contexts_overlap",
        target="crates/rumc-core/src/check.rs",
        diff_summary="allow overlapping linear contexts in App",
        killing_test="z3_agreement:app_overlap",
        replacements=(
            (
                "crates/rumc-core/src/check.rs",
                """                    if let Some((key, sp)) = first_overlap(&fn_uses, &arg_uses) {
                        let prev = fn_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());
                        return Err(RumError::diagnostic_with_related(
                            "R0201",
                            "variable used twice",
                            sp.clone(),
                            "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                            vec![prev],
                        ));
                    }""",
                """                    if false {
                        if let Some((key, sp)) = first_overlap(&fn_uses, &arg_uses) {
                            let prev = fn_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());
                            return Err(RumError::diagnostic_with_related(
                                "R0201",
                                "variable used twice",
                                sp.clone(),
                                "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                                vec![prev],
                            ));
                        }
                    }""",
            ),
            (
                "crates/rumc-core/src/check.rs",
                "    verify_tir(&result)?;",
                "    // verify_tir bypassed only inside mutant probe",
            ),
        ),
        probe_src="def bad : ((Bool -> Bool) -> (Bool -> Bool) -> Bool) -> (Bool -> Bool) -> Bool = fun k: (Bool -> Bool) -> (Bool -> Bool) -> Bool. fun f: Bool -> Bool. k f f",
        probe_term='("app", ("app", ("var", "k"), ("var", "f")), ("var", "f"))',
        probe_params='(("k", ("Fun", ("Fun", ("Bool",), ("Bool",)), ("Fun", ("Fun", ("Bool",), ("Bool",)), ("Bool",)))), ("f", ("Fun", ("Bool",), ("Bool",))))',
    ),
)


def _copy_sources(dst: Path) -> None:
    for rel in ("Cargo.toml", "Cargo.lock", "pyproject.toml", "rust-toolchain.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / rel, dst / rel)
    for rel_dir in ("crates", "python", "tests"):
        shutil.copytree(
            ROOT / rel_dir,
            dst / rel_dir,
            ignore=shutil.ignore_patterns("target", "corpus", "artifacts", "__pycache__", "*.so"),
        )


def _apply_mutant(dst: Path, mutant: Mutant) -> None:
    for rel, old, new in mutant.replacements:
        path = dst / rel
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{mutant.name}: expected 1 match for patch in {rel}, found {count}"
            )
        path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _run_mutant(mutant: Mutant, shared_target: Path) -> bool:
    with tempfile.TemporaryDirectory(prefix=f"rum-mut-{mutant.name}-") as tmp:
        work = Path(tmp)
        _copy_sources(work)
        _apply_mutant(work, mutant)

        env = dict(os.environ)
        env["CARGO_BUILD_JOBS"] = "8"
        env["CARGO_TARGET_DIR"] = str(shared_target)
        env["VIRTUAL_ENV"] = str(ROOT / ".venv")

        build = subprocess.run(
            [
                "maturin",
                "develop",
                "--offline",
                "--skip-install",
                "-j",
                "8",
                "-m",
                "crates/rumc-py/Cargo.toml",
            ],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode != 0:
            print(f"ERROR building mutant {mutant.name}:\n{build.stderr}")
            return False

        # For app_contexts_overlap use a well-typed-except-overlap source expression.
        probe_src = mutant.probe_src
        if mutant.name == "app_contexts_overlap":
            probe_src = (
                "def bad : (Bool -> Bool) -> Bool = "
                "fun f: Bool -> Bool. (fun g: Bool -> Bool. g true) f"
            )
            # Test overlapping App directly: `fun f. (fun a. fun b. true) f f`
            probe_src = (
                "def bad : ((Bool -> Bool) -> (Bool -> Bool) -> Bool) -> (Bool -> Bool) -> Bool = "
                "fun k: (Bool -> Bool) -> (Bool -> Bool) -> Bool. fun f: Bool -> Bool. k f f"
            )

        probe_script = f"""
import sys
sys.path.insert(0, {str(work / 'python')!r})
sys.path.insert(0, {str(work)!r})
import rumc
from tests.smt.rules import check_term

z_ok, _ = check_term({mutant.probe_term}, {mutant.probe_params})
try:
    rumc.check({probe_src!r})
    r_ok = True
except rumc.Diagnostic as exc:
    r_ok = False
    code = exc.code
except Exception as exc:
    print(f"UNEXPECTED_EXCEPTION:{{type(exc).__name__}}:{{exc}}", flush=True)
    sys.exit(2)

if z_ok != r_ok:
    print(f"MISMATCH: z3_ok={{z_ok}} rust_ok={{r_ok}}", flush=True)
    sys.exit(1)
print(f"SURVIVED: z3_ok={{z_ok}} rust_ok={{r_ok}}", flush=True)
sys.exit(0)
"""
        run_env = dict(os.environ)
        run_env["PYTHONPATH"] = f"{work / 'python'}:{work}"
        proc = subprocess.run(
            [sys.executable, "-c", probe_script],
            cwd=work,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 1 and "MISMATCH:" in proc.stdout:
            print(
                f"mutant={mutant.name} target={mutant.target} "
                f"diff_summary={mutant.diff_summary!r} "
                f"killing_test={mutant.killing_test} "
                f"evidence={proc.stdout.strip()!r} STATUS=KILLED"
            )
            return True
        print(
            f"mutant={mutant.name} target={mutant.target} "
            f"exit={proc.returncode} stdout={proc.stdout.strip()!r} "
            f"stderr={proc.stderr.strip()!r} STATUS=FAILED"
        )
        return False


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="rum-mut-target-") as target_tmp:
        shared_target = Path(target_tmp)
        killed = 0
        for mutant in MUTANTS:
            if _run_mutant(mutant, shared_target):
                killed += 1
    print(f"{killed}/{len(MUTANTS)} KILLED")
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
