#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

begin_schedule() {
  SCHEDULE="$1"
  TARGET_SECONDS="$2"
  local default_out="$ROOT/results/${SCHEDULE}-timings.json"
  if [[ "$SCOPE" == diagnostic ]]; then
    default_out="$ROOT/results/${SCHEDULE}-diagnostic-timings.json"
  fi
  OUT="${3:-$default_out}"
  LOCK_FILE="${RUM_LOCK_DIR:-/tmp}/rum-schedule.lock"
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "ABORT: another schedule holds $LOCK_FILE" >&2
    exit 3
  fi
  mkdir -p "$(dirname "$OUT")"
  STAGES_LOG="$(mktemp)"
  trap 'rm -f "$STAGES_LOG"' EXIT

  HEAD_START="$(git rev-parse HEAD)"
  TREE_START="$(git rev-parse 'HEAD^{tree}')"
  STARTED_AT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  TOTAL_START="$(date +%s)"
  OVERALL_RC=0
  MEM_ABORT=""
  write_report 2 running
}

check_mem() {
  local avail
  if ! avail="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"; then
    MEM_ABORT="Cannot read MemAvailable from /proc/meminfo"
  elif [[ ! "$avail" =~ ^[0-9]{1,18}$ ]]; then
    MEM_ABORT="Invalid MemAvailable reading in /proc/meminfo"
  elif [ "$avail" -lt 4194304 ]; then
    MEM_ABORT="MemAvailable=${avail} kB < 4194304 kB"
  else
    return 0
  fi
  echo "ABORT: $MEM_ABORT" >&2
  return 2
}

print_revision() {
  local label="$1"
  echo "=== REVISION (${label}) ==="
  echo "HEAD=$(git rev-parse HEAD)"
  echo "TREE=$(git rev-parse 'HEAD^{tree}')"
  echo "STATUS_SHORT=$(git status --short | tr '\n' ';')"
  echo "UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

write_report() {
  local overall_rc="$1" state="$2"
  local finished_at_utc total_end elapsed_wall
  finished_at_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  total_end="$(date +%s)"
  elapsed_wall=$((total_end - TOTAL_START))
  python3 - "$STAGES_LOG" "$OUT" "$TARGET_SECONDS" "$elapsed_wall" "$overall_rc" "$HEAD_START" "$TREE_START" "$STARTED_AT_UTC" "$finished_at_utc" "$SCHEDULE" "$SCOPE" "$state" "$MEM_ABORT" <<'PYEOF'
import json, subprocess, sys, tempfile
from pathlib import Path
stages_path, out_path, target_s, elapsed_s, rc, head, tree, started_utc, finished_utc, schedule, scope, state, abort_reason = sys.argv[1:]
rows = []
for line in Path(stages_path).read_text().splitlines():
    name, code, sec = line.split("\t")
    rows.append({"stage": name, "exit": int(code), "seconds": int(sec)})
active_s = sum(r["seconds"] for r in rows)
elapsed_i = int(elapsed_s)
target_i = int(target_s)
status = subprocess.check_output(["git", "status", "--short"], text=True).strip()
payload = {
    "schedule": schedule,
    "scope": scope,
    "state": state,
    "abort_reason": abort_reason or None,
    "head": head,
    "head_tree": tree,
    "git_status_short": status,
    "started_at_utc": started_utc,
    "finished_at_utc": None if state == "running" else finished_utc,
    "target_seconds": target_i,
    "active_stage_seconds": active_s,
    "elapsed_wall_seconds": elapsed_i,
    "within_target": elapsed_i <= target_i,
    "exit": int(rc),
    "stages": rows,
}
path = Path(out_path)
other = "weekly" if schedule == "nightly" else "nightly"
if path.resolve() == (Path("results") / f"{other}-timings.json").resolve():
    sys.exit("Schedule output cannot replace the other schedule report")
if scope == "diagnostic":
    reserved = (Path("results") / f"{kind}-timings.json" for kind in ("nightly", "weekly"))
    if any(path.resolve() == candidate.resolve() for candidate in reserved):
        sys.exit("Diagnostic output cannot replace the full schedule report")
    if path.exists() and json.loads(path.read_text()).get("scope") != "diagnostic":
        sys.exit("Diagnostic output cannot replace an existing full or unknown report")
with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
    f.write(json.dumps(payload, indent=2) + "\n")
Path(f.name).replace(path)
print(f"{schedule.upper()} scope={scope} state={state} active_stage_seconds={active_s} elapsed_wall_seconds={elapsed_i} target_seconds={target_i} within_target={payload['within_target']}")
PYEOF
}

run_stage() {
  local name="$1"
  shift
  if ! check_mem; then
    printf '%s\t2\t0\n' "$name" >> "$STAGES_LOG"
    if [ "$OVERALL_RC" -eq 0 ]; then OVERALL_RC=2; fi
    finish_schedule memory-abort
  fi
  local s0 s1 elapsed rc
  s0="$(date +%s)"
  set +e
  "$@"
  rc=$?
  LAST_RC=$rc
  set -e
  s1="$(date +%s)"
  elapsed=$((s1 - s0))
  printf '%s\t%s\t%s\n' "$name" "$rc" "$elapsed" >> "$STAGES_LOG"
  echo "STAGE $name: exit=$rc seconds=$elapsed"
  if [ "$rc" -ne 0 ] && [ "$OVERALL_RC" -eq 0 ]; then
    OVERALL_RC="$rc"
  fi
}

clean_lean_copy() {
  local tmp empty_cache rc=0
  tmp="$(mktemp -d /tmp/rum-lean-clean-XXXXXX)"
  empty_cache="$(mktemp -d /tmp/rum-lean-nocache-XXXXXX)"
  python3 - "$ROOT/lean" "$tmp/lean" <<'PYCOPY'
import shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".lake"))
PYCOPY
  # True clean Mathlib source build: no cached Mathlib .olean restoration.
  local last_cpu=$((LEAN_JOBS - 1))
  (cd "$tmp/lean" && env XDG_CACHE_HOME="$empty_cache" PATH="$HOME/.local/bin:$HOME/.elan/bin:$PATH" taskset -c "0-${last_cpu}" lake --no-cache build Rum rumlean) || rc=$?
  rm -rf "$tmp" "$empty_cache"
  return "$rc"
}

finish_schedule() {
  write_report "$OVERALL_RC" "${1:-finished}"
  print_revision "END"
  exit "$OVERALL_RC"
}

run_nightly() {
  FUZZ_SECONDS="${RUM_FUZZ_SECONDS:-600}"
  SMT_SIZE="${RUM_SMT_SIZE:-9}"
  PROFILE="${RUM_PROFILE:-nightly}"
  SCOPE=full
  if [[ "$FUZZ_SECONDS" != 600 || "$SMT_SIZE" != 9 || "$PROFILE" != nightly ]]; then
    SCOPE=diagnostic
  fi
  begin_schedule nightly 10800 "${RUM_NIGHTLY_OUT:-}"
  print_revision "START"
  run_stage "hypothesis_nightly" env RUM_PROFILE="$PROFILE" uv run --no-sync python -m pytest -q --ignore=tests/test_cuda.py \
    tests/test_conditional_properties.py tests/test_nat_author_differential.py tests/test_authors_oracle.py
  run_stage "z3_size_${SMT_SIZE}" env RUM_SMT_SIZE="$SMT_SIZE" uv run --no-sync python -m pytest -v -s tests/smt/test_agreement.py -k test_exhaustive_size7_z3_rust_agreement
  run_stage "kani" cargo kani -p rumc --output-format terse
  run_stage "fuzz_parse_${FUZZ_SECONDS}s" bash -c "cd '$ROOT/crates/rumc-core/fuzz' && cargo fuzz run parse -- -max_total_time=$FUZZ_SECONDS"
  run_stage "fuzz_check_${FUZZ_SECONDS}s" bash -c "cd '$ROOT/crates/rumc-core/fuzz' && cargo fuzz run check -- -max_total_time=$FUZZ_SECONDS"
  finish_schedule
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

FUZZ_SECONDS="${RUM_WEEKLY_FUZZ_SECONDS:-3600}"
LEAN_JOBS="${RUM_LEAN_JOBS:-6}"
MUTANT_JOBS="${RUM_MUTANT_JOBS-4}"
case "$MUTANT_JOBS" in
  [1234]) ;;
  *) echo "RUM_MUTANT_JOBS must be an integer from 1 to 4" >&2; exit 2 ;;
esac
SCOPE=full
if [[ "$FUZZ_SECONDS" != 3600 || "${RUM_WEEKLY_SKIP_FUZZ:-0}" == 1 ]]; then
  SCOPE=diagnostic
fi
begin_schedule weekly 43200 "${RUM_WEEKLY_OUT:-}"
print_revision "START"
run_stage "python_mutants" uv run --no-sync python tools/run_mutants.py
run_stage "rust_frontend_mutants" uv run --no-sync python tools/run_rust_frontend_mutants.py
run_stage "smt_mutants" uv run --no-sync python tools/run_smt_mutants.py
run_stage "kani_mutants" uv run --no-sync python tools/run_kani_mutants.py
run_stage "lean_mutants" bash tools/run_lean_mutants.sh
prior_rc=$OVERALL_RC
mkdir -p "$ROOT/results/cargo-mutants"
mutants_dir="$(mktemp -d "$ROOT/results/cargo-mutants/run.XXXXXXXX")"
echo "Mutation output: $mutants_dir"
run_stage "cargo_mutants_rumc_core" env CARGO_BUILD_JOBS=1 cargo mutants --package rumc --exclude crates/rumc-core/src/kani.rs --exclude crates/rumc-core/src/kani_support.rs --exclude crates/rumc-core/src/bin/emit_schema.rs --jobs "$MUTANT_JOBS" --timeout 120 --output "$mutants_dir"
mutants_rc=$LAST_RC
run_stage "verify_mutants" uv run --no-sync python tools/verify_mutants.py \
  --mutants-dir "$mutants_dir" --equivalent "$ROOT/tools/equivalent_mutants.toml" --cargo-exit "$mutants_rc"
# Only a complete run with exclusively justified misses can clear exit 2.
if (( mutants_rc == 2 && LAST_RC == 0 )); then
  OVERALL_RC=$prior_rc
fi
if [ "${RUM_WEEKLY_SKIP_FUZZ:-0}" != "1" ]; then
  run_stage "fuzz_parse_${FUZZ_SECONDS}s" bash -c "cd '$ROOT/crates/rumc-core/fuzz' && cargo fuzz run parse -- -max_total_time=$FUZZ_SECONDS"
  run_stage "fuzz_check_${FUZZ_SECONDS}s" bash -c "cd '$ROOT/crates/rumc-core/fuzz' && cargo fuzz run check -- -max_total_time=$FUZZ_SECONDS"
fi
run_stage "lean_clean_copy" clean_lean_copy

finish_schedule
