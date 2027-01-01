#!/bin/bash
set -u
export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LEAN_DIR="$ROOT/lean"
cd "$LEAN_DIR" || exit 1

LEAN_BIN="$(command -v lean)"
if [ -z "$LEAN_BIN" ]; then
  echo "lean mutants: lean binary not found"
  exit 1
fi
LEAN_CPUS="$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:8])))')" || exit 1
if [ -z "$LEAN_CPUS" ]; then
  echo "lean mutants: failed to resolve inherited CPU affinity" >&2
  exit 1
fi
BASE_LEAN_PATH="$(taskset -c "$LEAN_CPUS" lake env printenv LEAN_PATH)"
if [ -z "$BASE_LEAN_PATH" ]; then
  echo "lean mutants: failed to resolve LEAN_PATH"
  exit 1
fi

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

failed=0

run_patch_mutant() {
  local name="$1"
  local rel_file="$2"
  local old_str="$3"
  local new_str="$4"
  local def_end_guard="$5"
  local check_dep_rel="${6:-}"

  local work="$tmpdir/$name"
  mkdir -p "$work/out/Rum" "$work/Rum"
  ln -s "$LEAN_DIR/.lake/build/lib/lean/Rum/"*.olean "$work/out/Rum/"
  rm -f "$work/out/${rel_file%.lean}.olean"
  for dep in $check_dep_rel; do
    rm -f "$work/out/${dep%.lean}.olean"
  done
  cp "$LEAN_DIR/$rel_file" "$work/$rel_file"

  local patch_info
  patch_info=$(python3 - "$work/$rel_file" "$LEAN_DIR/$rel_file" "$old_str" "$new_str" <<'PY'
import difflib, sys
patched_path, orig_path, old, new = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
s = open(orig_path, encoding="utf-8").read()
count = s.count(old)
if count != 1:
    sys.stderr.write(f"anchor matched {count} times (expected 1)\n")
    sys.exit(2)
updated = s.replace(old, new, 1)
if updated == s:
    sys.stderr.write("patch produced no change\n")
    sys.exit(3)
open(patched_path, "w", encoding="utf-8").write(updated)
orig_lines = s.splitlines()
new_lines = updated.splitlines()
diff = list(difflib.unified_diff(orig_lines, new_lines, lineterm="", n=0))
changed = []
for line in diff:
    if line.startswith(("@@", "---", "+++")):
        continue
    if line.startswith(("-", "+")):
        changed.append(line.strip())
start_line = 0
for i, (a, b) in enumerate(zip(orig_lines, new_lines), 1):
    if a != b:
        start_line = i
        break
print(f"{start_line}|{len(old.splitlines())}|{' ;; '.join(changed[:4])}")
PY
)
  local prc=$?
  echo "=== mutant: $name ==="
  echo "target: $rel_file"
  if [ "$prc" != "0" ]; then
    echo "exit_code: $prc"
    echo "diagnostic: patch failed"
    echo "STATUS=INVALID_ERROR"
    failed=1
    return
  fi

  local mut_start mut_span diff_summary
  mut_start="${patch_info%%|*}"
  local rest="${patch_info#*|}"
  mut_span="${rest%%|*}"
  diff_summary="${rest#*|}"
  local mut_end=$((mut_start + mut_span - 1))
  echo "diff_line: $mut_start..$mut_end"
  echo "diff_summary: $diff_summary"

  local out_olean="$work/out/${rel_file%.lean}.olean"
  local log="$work/build.log"
  local lpath="$work/out:$BASE_LEAN_PATH"

  local fail_file=""
  local fail_log=""
  local fail_rc=0

  taskset -c "$LEAN_CPUS" env LEAN_PATH="$lpath" timeout 120 "$LEAN_BIN" -R "$work" "$work/$rel_file" -o "$out_olean" >"$log" 2>&1
  local rc=$?
  if [ "$rc" != "0" ]; then
    fail_file="$rel_file"
    fail_log="$log"
    fail_rc="$rc"
  elif [ -n "$check_dep_rel" ]; then
    for dep in $check_dep_rel; do
      local dep_olean="$work/out/${dep%.lean}.olean"
      local dep_log="$work/$(basename "$dep").log"
      taskset -c "$LEAN_CPUS" env LEAN_PATH="$lpath" timeout 120 "$LEAN_BIN" -R "$LEAN_DIR" "$LEAN_DIR/$dep" -o "$dep_olean" >"$dep_log" 2>&1
      local drc=$?
      if [ "$drc" != "0" ]; then
        fail_file="$dep"
        fail_log="$dep_log"
        fail_rc="$drc"
        break
      fi
    done
  fi

  if [ -z "$fail_log" ]; then
    echo "exit_code: 0"
    echo "diagnostic: patched module and checked dependents compiled cleanly"
    echo "STATUS=SURVIVED"
    failed=1
    return
  fi

  echo "failed_in: $fail_file"
  echo "exit_code: $fail_rc"

  local verdict
  verdict=$(python3 - "$fail_log" "$fail_rc" "$rel_file" "$fail_file" "$mut_start" "$mut_end" "$def_end_guard" <<'PY'
import re, sys

log_path, rc, rel_file, fail_file, mut_start, mut_end, def_end = (
    sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4],
    int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]),
)
text = open(log_path, encoding="utf-8", errors="replace").read()

if rc in (124, 137):
    print("INVALID_ERROR|timeout or killed|none|command timed out or received SIGKILL")
    sys.exit(0)

infra_patterns = [
    r"must be contained in root directory",
    r"unknown module prefix",
    r"object file .* of module .* does not exist",
    r"no such file or directory",
    r"cannot read",
    r"failed to import",
    r"unexpected token",
    r"expected token",
    r"expected command",
    r"invalid syntax",
    r"out of memory",
    r"memory allocation failed",
    r"internal exception",
]
for pat in infra_patterns:
    m = re.search(pat, text, re.IGNORECASE)
    if m:
        line = next((ln for ln in text.splitlines() if m.group(0).lower() in ln.lower()), m.group(0))
        print(f"INVALID_ERROR|disallowed diagnostic ({pat})|none|{line.strip()}")
        sys.exit(0)

err_lines = [ln for ln in text.splitlines() if ": error:" in ln]
if not err_lines:
    last = text.splitlines()[-1].strip() if text.splitlines() else "empty log"
    print(f"INVALID_ERROR|no structured Lean error line|none|{last}")
    sys.exit(0)

first_err = err_lines[0]
first_bad = [r"unknown identifier", r"unknown constant"]
for pat in first_bad:
    if re.search(pat, first_err, re.IGNORECASE):
        print(f"INVALID_ERROR|disallowed primary diagnostic ({pat})|none|{first_err.strip()}")
        sys.exit(0)

good_patterns = [
    r"application type mismatch",
    r"type mismatch",
    r"unsolved goals",
    r"tactic failed",
    r"tactic .* failed",
    r"has type",
]

m = re.match(r"^(.*?):(\d+):(\d+): error:\s*(.*)$", first_err)
if not m:
    print(f"INVALID_ERROR|unparseable Lean error line|{fail_file}|{first_err.strip()}")
    sys.exit(0)

lineno = int(m.group(2))
col_s = m.group(3)
msg = m.group(4)
if fail_file == rel_file and mut_start <= lineno <= max(mut_end, def_end):
    print(f"INVALID_ERROR|primary error falls inside mutated definition|{fail_file}:{lineno}:{col_s}|{first_err.strip()}")
    sys.exit(0)

if any(re.search(gp, msg, re.IGNORECASE) for gp in good_patterns):
    print(f"KILLED|proof/type failure outside mutated definition|{fail_file}:{lineno}:{col_s}|{first_err.strip()}")
    sys.exit(0)

print(f"INVALID_ERROR|primary error did not match required proof failure|{fail_file}:{lineno}:{col_s}|{first_err.strip()}")
PY
)

  local status reason location excerpt
  status="${verdict%%|*}"
  local vrest="${verdict#*|}"
  reason="${vrest%%|*}"
  vrest="${vrest#*|}"
  location="${vrest%%|*}"
  excerpt="${vrest#*|}"

  echo "reason: $reason"
  echo "location: $location"
  echo "diagnostic: $excerpt"
  echo "STATUS=$status"
  if [ "$status" != "KILLED" ]; then
    failed=1
  fi
}

echo "=== production-definition Lean mutants ==="
run_patch_mutant "succ_drops_head" \
  "Rum/General.lean" \
  "def genNatSucc : Sem Ty.nat → Sem Ty.nat := Finsupp.mapDomain (fun n => n + 1)" \
  "def genNatSucc : Sem Ty.nat → Sem Ty.nat := Finsupp.mapDomain (fun n => n - 1)" \
  129 \
  "Rum/GeneralDenote.lean Rum/GeneralLink.lean"

run_patch_mutant "if_coeffs_swapped" \
  "Rum/GeneralDenote.lean" \
  "refine ⟨fun env => P env 0 • L env + P env 1 • R env, ?_, ?_⟩" \
  "refine ⟨fun env => P env 1 • L env + P env 0 • R env, ?_, ?_⟩" \
  286

run_patch_mutant "iter_off_by_one" \
  "Rum/GeneralDenote.lean" \
  "(linCombo (fun n => (S ^ n) (idz.1 env))) (ihc.1 env), ?_⟩" \
  "(linCombo (fun n => (S ^ (n + 1)) (idz.1 env))) (ihc.1 env), ?_⟩" \
  670

run_patch_mutant "app_transposed" \
  "Rum/CorePlan.lean" \
  "def constMapLin (M : Fin 2 → Fin 2 → ℚ) : Sem (Ty.arr Ty.bool Ty.bool) :=
  { toFun := fun x => fun i => (M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1
    map_add' := by
      intro x y
      funext i
      change (M i 0 : ℝ) * (x 0 + y 0) + (M i 1 : ℝ) * (x 1 + y 1) =
        ((M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1) +
          ((M i 0 : ℝ) * y 0 + (M i 1 : ℝ) * y 1)
      ring
    map_smul' := by
      intro c x
      funext i
      change (M i 0 : ℝ) * (c * x 0) + (M i 1 : ℝ) * (c * x 1) =
        c * ((M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1)
      ring }" \
  "def constMapLin (M : Fin 2 → Fin 2 → ℚ) : Sem (Ty.arr Ty.bool Ty.bool) :=
  { toFun := fun x => fun i => (M 0 i : ℝ) * x 0 + (M 1 i : ℝ) * x 1
    map_add' := by
      intro x y
      funext i
      change (M 0 i : ℝ) * (x 0 + y 0) + (M 1 i : ℝ) * (x 1 + y 1) =
        ((M 0 i : ℝ) * x 0 + (M 1 i : ℝ) * x 1) +
          ((M 0 i : ℝ) * y 0 + (M 1 i : ℝ) * y 1)
      ring
    map_smul' := by
      intro c x
      funext i
      change (M 0 i : ℝ) * (c * x 0) + (M 1 i : ℝ) * (c * x 1) =
        c * ((M 0 i : ℝ) * x 0 + (M 1 i : ℝ) * x 1)
      ring }" \
  45

run_patch_mutant "bool_case_swapped_subst" \
  "Rum/CaseBool.lean" \
  "  Term.cond (Term.var i) (substB i true e) (substB i false e)" \
  "  Term.cond (Term.var i) (substB i false e) (substB i true e)" \
  24

echo "=== mutant: weakened_statement ==="
echo "target: Statements.lean"
wk_repo="$tmpdir/weakened_repo"
mkdir -p "$wk_repo/lean" "$wk_repo/tools"
cp "$ROOT/tools/check_statements.py" "$wk_repo/tools/check_statements.py"
cp "$LEAN_DIR/statements.sha256" "$wk_repo/lean/statements.sha256"
cp "$LEAN_DIR/Statements.lean" "$wk_repo/lean/Statements.lean"
python3 - "$wk_repo/lean/Statements.lean" <<'PY'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = "    ∀ x ∈ consumedIds e Γ, IsLinearIn T x (compile d) :="
if s.count(old) != 1:
    sys.stderr.write("anchor match error in Statements.lean\n")
    sys.exit(2)
open(p, "w", encoding="utf-8").write(s.replace(old, "    True :=", 1))
PY
wk_out=$(python3 "$wk_repo/tools/check_statements.py" 2>&1)
wk_rc=$?
manifest_sha=$(cut -d' ' -f1 "$LEAN_DIR/statements.sha256")
weakened_sha=$(sha256sum "$wk_repo/lean/Statements.lean" | cut -d' ' -f1)
echo "diff_summary: - ∀ x ∈ consumedIds e Γ, IsLinearIn T x (compile d) := ;; + True :="
echo "exit_code: $wk_rc"
echo "expected_sha256: $manifest_sha"
echo "actual_sha256: $weakened_sha"
echo "diagnostic: $wk_out"
if [ "$wk_rc" != "0" ] && echo "$wk_out" | grep -q "MISMATCH statements=${weakened_sha} manifest=${manifest_sha}"; then
  echo "STATUS=KILLED"
else
  echo "STATUS=INVALID_ERROR"
  failed=1
fi

echo "=== summary ==="
if [ "$failed" = "0" ]; then
  echo "lean_mutants: 6/6 KILLED"
  exit 0
fi
echo "lean_mutants: FAILURE"
exit 1
