check-cuda:
    uv run --no-sync python tools/run_checks.py --target cuda

check-cpu:
    uv run --no-sync python tools/run_checks.py --target cpu
