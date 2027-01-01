"""Run the Rust front-end replacement mutants in isolated temp copies."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_MEM_KB = 4 * 1024 * 1024


@dataclass(frozen=True)
class RustMutant:
    name: str
    target: str
    old: str
    new: str
    killing_test: str
    diff_summary: str


MUTANTS: tuple[RustMutant, ...] = (
    RustMutant(
        name="rust_resolve_allows_shadow",
        target="crates/rumc-core/src/resolve.rs",
        old=(
            "                    if let Some(prev) = scope.get(name) {\n"
            "                        return Err(RumError::diagnostic_with_related(\n"
            '                            "R0102",\n'
            '                            crate::diag::diag_msg!("shadowed binder {name}"),\n'
            "                            site.clone(),\n"
            '                            "Rename the inner binder and its uses.",\n'
            "                            vec![prev.span.clone()],\n"
            "                        ));\n"
            "                    }"
        ),
        new=(
            "                    if false {\n"
            "                        if let Some(prev) = scope.get(name) {\n"
            "                            return Err(RumError::diagnostic_with_related(\n"
            '                                "R0102",\n'
            '                                crate::diag::diag_msg!("shadowed binder {name}"),\n'
            "                                site.clone(),\n"
            '                                "Rename the inner binder and its uses.",\n'
            "                                vec![prev.span.clone()],\n"
            "                            ));\n"
            "                        }\n"
            "                    }"
        ),
        killing_test="error_codes_and_precedence",
        diff_summary="bypass R0102 binder shadowing check in resolve()",
    ),
    RustMutant(
        name="rust_check_allows_unused_param",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    if !body_uses.contains_key(&b.id) {\n"
            '                        let vname = expr.name.as_deref().unwrap_or("");\n'
            "                        return Err(RumError::diagnostic(\n"
            '                            "R0202",\n'
            '                            crate::diag::diag_msg!("unused variable {vname}"),\n'
            "                            b.span.clone(),\n"
            "                            crate::diag::diag_msg!(\n"
            '                                "Use {vname} exactly once in the body, or remove the binder."\n'
            "                            ),\n"
            "                        ));\n"
            "                    }"
        ),
        new=(
            "                    if false && !body_uses.contains_key(&b.id) {\n"
            '                        let vname = expr.name.as_deref().unwrap_or("");\n'
            "                        return Err(RumError::diagnostic(\n"
            '                            "R0202",\n'
            '                            crate::diag::diag_msg!("unused variable {vname}"),\n'
            "                            b.span.clone(),\n"
            "                            crate::diag::diag_msg!(\n"
            '                                "Use {vname} exactly once in the body, or remove the binder."\n'
            "                            ),\n"
            "                        ));\n"
            "                    }"
        ),
        killing_test="error_codes_and_precedence",
        diff_summary="bypass R0202 unused Fun parameter check in check()",
    ),
    RustMutant(
        name="rust_check_allows_duplicate_if_cond",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    for branch_uses in [&left_uses, &right_uses] {\n"
            "                        if let Some((key, sp)) = first_overlap(&pred_uses, branch_uses) {"
        ),
        new=(
            "                    for branch_uses in [&left_uses, &right_uses] {\n"
            "                        if let Some((key, sp)) = first_overlap(&pred_uses, branch_uses) {\n"
            "                            let _ = (key, sp);\n"
            "                            continue;\n"
            "                        }\n"
            "                        if let Some((key, sp)) = None::<(u32, &Span)> {"
        ),
        killing_test="error_codes_and_precedence",
        diff_summary="bypass R0201 condition/branch overlap check in If",
    ),
    RustMutant(
        name="rust_check_allows_app_overlap",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    if let Some((key, sp)) = first_overlap(&fn_uses, &arg_uses) {\n"
            "                        let prev = fn_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());"
        ),
        new=(
            "                    if let Some((key, sp)) = if false {\n"
            "                        first_overlap(&fn_uses, &arg_uses)\n"
            "                    } else {\n"
            "                        None\n"
            "                    } {\n"
            "                        let prev = fn_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());"
        ),
        killing_test="error_codes_and_precedence",
        diff_summary="bypass R0201 fn/arg linear context overlap check in App",
    ),
    RustMutant(
        name="rust_lower_swaps_bool_bases",
        target="crates/rumc-core/src/lower.rs",
        old="                        let idx = if node.kind == TirKind::True { 0 } else { 1 };",
        new="                        let idx = if node.kind == TirKind::True { 1 } else { 0 };",
        killing_test="bool_basis_indices_distinct",
        diff_summary="swap basis indices 0 and 1 for True and False in lower.rs",
    ),
    RustMutant(
        name="rust_types_eq_breaks_fun",
        target="crates/rumc-core/src/types.rs",
        old=(
            "                (Type::Fun(la, lr), Type::Fun(ra, rr)) => {\n"
            "                    work.push((la.as_ref(), ra.as_ref()));\n"
            "                    work.push((lr.as_ref(), rr.as_ref()));\n"
            "                }"
        ),
        new=(
            "                (Type::Fun(la, lr), Type::Fun(ra, rr)) => {\n"
            "                    let _ = (la, lr, ra, rr);\n"
            "                }"
        ),
        killing_test="deep_type_equality_and_mismatch",
        diff_summary="treat all Fun types as equal in PartialEq for Type",
    ),
    RustMutant(
        name="rust_check_if_merges_leftovers",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    if !diff.is_empty() {\n"
            "                        let variables = diff"
        ),
        new=(
            "                    if false && !diff.is_empty() {\n"
            "                        let variables = diff"
        ),
        killing_test="if_merged_leftovers_rejected",
        diff_summary="accept mismatched leftover contexts across If branches",
    ),
    RustMutant(
        name="rust_check_if_accepts_disjoint_branches",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    if !diff.is_empty() {\n"
            "                        let variables = diff"
        ),
        new=(
            "                    let disjoint = left_uses.keys().all(|k| !right_uses.contains_key(k));\n"
            "                    if !disjoint && !diff.is_empty() {\n"
            "                        let variables = diff"
        ),
        killing_test="disjoint_branch_contexts_rejected",
        diff_summary="accept disjoint linear contexts across If branches",
    ),
    RustMutant(
        name="rust_check_iter_allows_capture",
        target="crates/rumc-core/src/check.rs",
        old=(
            "                    if let Some((key, sp)) = first_capture {\n"
            '                        let vname = names.get(&key).map(|s| s.as_str()).unwrap_or("");'
        ),
        new=(
            "                    if let Some((key, sp)) = if false { first_capture } else { None } {\n"
            '                        let vname = names.get(&key).map(|s| s.as_str()).unwrap_or("");'
        ),
        killing_test="error_codes_and_precedence",
        diff_summary="bypass R0208 outer linear capture check in Iter step",
    ),
    RustMutant(
        name="rust_normalize_marks_all_slots_multilinear",
        target="crates/rumc-core/src/normalize.rs",
        old="        .filter_map(|(i, b)| if exempt.contains(&b) { None } else { Some(i) })",
        new="        .filter_map(|(i, _b)| Some(i))",
        killing_test="iter_hole_state_origin_exempt",
        diff_summary="ignore exempt set in multilinear_slots()",
    ),
    RustMutant(
        name="rust_normalize_iter_marks_count_instead_of_base",
        target="crates/rumc-core/src/normalize.rs",
        old=(
            "                let base_ctx = norm\n"
            "                    .ctx_of(norm.nodes[n.children[1].0 as usize].ctx)\n"
            "                    .unwrap_or(&[]);"
        ),
        new=(
            "                let base_ctx = norm\n"
            "                    .ctx_of(norm.nodes[n.children[0].0 as usize].ctx)\n"
            "                    .unwrap_or(&[]);"
        ),
        killing_test="iter_hole_state_origin_exempt",
        diff_summary="track iter count context instead of base context in origins",
    ),
    RustMutant(
        name="rust_lir_opt_folds_hole_iter",
        target="crates/rumc-core/src/lir_opt.rs",
        old=(
            '            let is_closed = !matches!(op.tag.as_str(), "Input" | "Param" | "Hole")\n'
            "                && args_closed\n"
            "                && !branch_opaque;"
        ),
        new=(
            '            let is_closed = !matches!(op.tag.as_str(), "Input" | "Param" | "Hole")\n'
            "                && args_closed\n"
            "                && { let _ = branch_opaque; true };"
        ),
        killing_test="hole_iter_not_folded",
        diff_summary="drop !branch_opaque guard when computing is_closed in finish_inner()",
    ),
    RustMutant(
        name="rust_hash_ignores_buffer_entries",
        target="crates/rumc-core/src/hash.rs",
        old="        .map(|b| json!([b.name, b.shape, b.entries]))",
        new="        .map(|b| json!([b.name, b.shape]))",
        killing_test="layout_hash_covers_buffer_entries",
        diff_summary="omit buffer entries from canonical layout hash payload",
    ),
    RustMutant(
        name="rust_wire_eager_root_work",
        target="crates/rumc-core/src/hash.rs",
        old="    let mut tasks = vec![Frame::ReadOps(root_len)];",
        new="    let mut tasks: Vec<Frame> = (0..root_len).map(|_| Frame::ReadOps(1)).collect();",
        killing_test="layout_wire_truncated_counts",
        diff_summary="queue root operations eagerly from an untrusted wire count",
    ),
    RustMutant(
        name="rust_r0401_omits_product",
        target="crates/rumc-core/src/types.rs",
        old='format!("dimension overflow for type {ty_desc}: product {product} exceeds u64")',
        new='format!("dimension overflow for type {ty_desc}")',
        killing_test="r0401_names_type_and_product",
        diff_summary="omit exact product from R0401 dimension overflow message",
    ),
    RustMutant(
        name="rust_r0402_omits_buffer_and_type",
        target="crates/rumc-core/src/lower.rs",
        old="""                crate::diag::diag_msg!(
                    "materialization needs {} elements, budget {}; largest buffer {} ({} elems), type {} ({})",
                    n,
                    self.dense,
                    self.largest_buffer_name,
                    self.largest_buffer_elems,
                    ty_name,
                    label
                ),""",
        new="""                {
                    let _ = (&self.largest_buffer_name, self.largest_buffer_elems, ty_name, label);
                    crate::diag::diag_msg!(
                        "materialization needs {} elements, budget {}",
                        n,
                        self.dense
                    )
                },""",
        killing_test="r0402_names_budget_largest_buffer_and_type",
        diff_summary="omit largest buffer and type from Budget::reserve_for R0402 message",
    ),
    RustMutant(
        name="rust_einsum_fusion_label_limit",
        target="crates/rumc-core/src/lower.rs",
        old="if order.len() > LETTERS.len() {",
        new="if order.len() > 1000 {",
        killing_test="einsum_fusion_limit_enforced",
        diff_summary="bypass 52-label einsum fusion guard in make_bool_layout_inner",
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
    shutil.copytree(ROOT / "examples", dest / "examples")


def _apply_patch(dest: Path, mutant: RustMutant) -> None:
    path = dest / mutant.target
    text = path.read_text(encoding="utf-8")
    count = text.count(mutant.old)
    if count != 1:
        raise RuntimeError(f"{mutant.name}: expected 1 patch match in {mutant.target}, found {count}")
    path.write_text(text.replace(mutant.old, mutant.new, 1), encoding="utf-8")


def _run_one(mutant: RustMutant, shared_target: Path) -> bool:
    avail = _mem_available_kb()
    if avail < MIN_MEM_KB:
        print(f"mutant={mutant.name} STATUS=ABORTED reason='MemAvailable {avail} kB < 4 GB'")
        return False

    with tempfile.TemporaryDirectory(prefix=f"rum-rs-mutant-{mutant.name}-") as tmp:
        ws = Path(tmp)
        _copy_workspace(ws)
        _apply_patch(ws, mutant)

        env = os.environ.copy()
        jobs = min(8, int(env.get("CARGO_BUILD_JOBS", "8")))
        if jobs < 1:
            raise ValueError("CARGO_BUILD_JOBS must be positive")
        env["CARGO_BUILD_JOBS"] = str(jobs)
        env["CARGO_TARGET_DIR"] = str(shared_target)

        proc = subprocess.run(
            [
                "cargo",
                "test",
                "-p",
                "rumc",
                "--test",
                "core_tests",
                mutant.killing_test,
                "--",
                "--exact",
            ],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "error[E" in out or "could not compile" in out or "internal compiler error" in out:
            print(f"mutant={mutant.name} target={mutant.target} STATUS=ERROR reason='compile failure'")
            print(out[-1500:])
            return False

        expected_fail = f"test {mutant.killing_test} ... FAILED"
        if proc.returncode != 0 and expected_fail in out:
            print(
                f"mutant={mutant.name} target={mutant.target} "
                f"diff_summary='{mutant.diff_summary}' "
                f"killing_test={mutant.killing_test} STATUS=KILLED"
            )
            return True

        print(
            f"mutant={mutant.name} target={mutant.target} "
            f"killing_test={mutant.killing_test} STATUS=SURVIVED rc={proc.returncode}"
        )
        print(out[-1000:])
        return False


def main() -> int:
    killed = 0
    with tempfile.TemporaryDirectory(prefix="rum-rs-mutants-target-") as target_tmp:
        shared_target = Path(target_tmp)
        for mutant in MUTANTS:
            if _run_one(mutant, shared_target):
                killed += 1
    print(f"{killed}/{len(MUTANTS)} KILLED")
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main())
