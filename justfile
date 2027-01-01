check:
    uv run --no-sync python tools/run_check_timings.py

check-timed: check

check-cpu: _check_cargo_jobs
    cargo fmt --check
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS-8}" cargo clippy --workspace --all-targets -- -D warnings
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS-8}" cargo test --workspace
    uv run --no-sync python tools/check_stub_drift.py
    uv run --no-sync python tools/run_checks.py --target cpu

bench:
    RUM_REQUIRE_CUDA=1 uv run --no-sync python benches/run_benches.py --mode full --reps 30 --warmup 5 --out results/benches.json

nightly:
    bash tools/run_nightly.sh

weekly:
    bash tools/run_weekly.sh

rust: _check_cargo_jobs
    cargo fmt --check
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS-8}" cargo clippy --workspace --all-targets -- -D warnings
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS-8}" cargo test --workspace
    cargo deny check

kani:
    cargo kani -p rumc --output-format terse
    uv run --no-sync python tools/run_kani_mutants.py

smt:
    (cd lean && lake --wfail build rumlean)
    uv run --no-sync python -m pytest -v -s tests/smt/test_agreement.py
    uv run --no-sync python tools/run_smt_mutants.py

lean:
    (cd lean && lake build)
    python3 tools/check_statements.py
    uv run --no-sync python tools/check_lean_diff.py
    bash tools/run_lean_mutants.sh

mutants:
    uv run --no-sync python tools/run_mutants.py
    uv run --no-sync python tools/run_rust_frontend_mutants.py
    uv run --no-sync python tools/run_smt_mutants.py
    uv run --no-sync python tools/run_kani_mutants.py
    bash tools/run_lean_mutants.sh

wheels:
    uv run --no-sync maturin build --release -m crates/rumc-py/Cargo.toml

_check_cargo_jobs:
    @case "${CARGO_BUILD_JOBS-8}" in [12345678]) ;; *) echo "CARGO_BUILD_JOBS must be an integer from 1 to 8" >&2; exit 2;; esac
