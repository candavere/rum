check:
    cargo fmt --check
    CARGO_BUILD_JOBS=8 cargo clippy --workspace --all-targets -- -D warnings
    CARGO_BUILD_JOBS=8 cargo test --workspace
    cargo deny check
    uv run --no-sync python tools/check_stub_drift.py
    uv run --no-sync python tools/run_checks.py --target cuda
    cargo kani -p rumc --output-format terse
    uv run --no-sync python tools/run_kani_mutants.py
    uv run --no-sync python tools/run_smt_mutants.py
    uv run --no-sync python tools/run_rust_frontend_mutants.py
    python3 tools/check_statements.py
    uv run --no-sync python tools/check_lean_diff.py
    bash tools/run_lean_mutants.sh

check-cpu:
    cargo fmt --check
    CARGO_BUILD_JOBS=8 cargo clippy --workspace --all-targets -- -D warnings
    CARGO_BUILD_JOBS=8 cargo test --workspace
    uv run --no-sync python tools/check_stub_drift.py
    uv run --no-sync python tools/run_checks.py --target cpu

rust:
    cargo fmt --check
    CARGO_BUILD_JOBS=8 cargo clippy --workspace --all-targets -- -D warnings
    CARGO_BUILD_JOBS=8 cargo test --workspace
    cargo deny check

kani:
    cargo kani -p rumc --output-format terse
    uv run --no-sync python tools/run_kani_mutants.py

smt:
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
