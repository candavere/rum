"""Check mandatory benchmark results through the command entry point."""

import json
import runpy
import sys
from itertools import accumulate, cycle
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_check_requires_cuda_benchmarks(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    main = runpy.run_path(str(ROOT / "benches/run_benches.py"))["main"]
    namespace = main.__globals__
    monkeypatch.setitem(namespace, "_environment", lambda: {"cuda_available": True})
    scenarios = (
        ("check", set(), 0),
        ("check", {"P1", "P2", "P3", "P6", "P7"}, 0),
        ("check", {"P4"}, 1),
        ("check", {"P5"}, 1),
        ("full", {"P4", "P5"}, 0),
    )
    for mode, misses, expected in scenarios:
        for i in range(1, 8):
            name = f"P{i}"
            row = {
                "id": name,
                "metric": name,
                "median_ms": 1.0,
                "iqr_ms": 0.0,
                "limiter": "compute",
                "status": "MISSED" if name in misses else "MET",
            }
            monkeypatch.setitem(
                namespace, f"_bench_p{i}", lambda reps, warmup, row=row: row
            )
        report = tmp_path / "benches.json"
        monkeypatch.setattr(
            sys, "argv", ["run_benches.py", "--mode", mode, "--out", str(report)]
        )
        status = main()
        payload = json.loads(report.read_text())
        assert payload["mode"] == mode
        assert [row["id"] for row in payload["benchmarks"]] == [
            f"P{i}" for i in range(1, 8)
        ]
        assert {
            row["id"] for row in payload["benchmarks"] if row["status"] == "MISSED"
        } == misses
        assert status == expected


@pytest.mark.parametrize("miss", [None, 0, 18], ids=["pass", "warmup", "timed"])
def test_p6_runs_every_budget_case(monkeypatch, miss):
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = runpy.run_path(str(ROOT / "benches/run_benches.py"))
    cases = {
        ("max_dense_elems", 8): "R0402",
        ("max_nat_support", 4): "R0404",
        ("max_plan_ops", 1): "R0405",
    }
    calls = []

    def compile_stub(_source, **kwargs):
        case = next(iter(kwargs.items()))
        calls.append(case)
        if len(calls) - 1 == miss:
            return
        raise namespace["rumc"].RumError(cases[case], "test failure")

    monkeypatch.setattr(namespace["rumc"], "compile", compile_stub)
    p6 = namespace["_bench_p6"](reps=30, warmup=5)
    assert p6["id"] == "P6"
    assert p6["status"] == ("MET" if miss is None else "MISSED")
    assert p6["all_enforced"] == (miss is None)
    assert p6["n"] == 30
    assert calls == list(cases) * 35


def test_p4_times_completed_work(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    bench = runpy.run_path(str(ROOT / "benches/run_benches.py"))["_bench_p4"]
    namespace = bench.__globals__
    torch = namespace["torch"]
    elapsed, queued, mode = 0, 0, 1

    def forward(_n, _x):
        nonlocal queued
        queued += 1_000_000

    def set_mode(value):
        nonlocal mode
        mode = value

    def synchronize():
        nonlocal elapsed, queued
        if mode == "error":
            raise RuntimeError("called a synchronizing CUDA operation")
        elapsed += queued
        queued = 0

    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_sync_debug_mode=lambda: mode,
        set_sync_debug_mode=set_mode,
        synchronize=synchronize,
    )
    monkeypatch.setitem(
        namespace, "time", SimpleNamespace(perf_counter_ns=lambda: elapsed)
    )
    monkeypatch.setitem(
        namespace,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            float32=torch.float32,
            tensor=lambda data, device, dtype: torch.tensor(data, dtype=dtype),
            full=lambda shape, value, device, dtype: torch.full(shape, value, dtype=dtype),
        ),
    )
    monkeypatch.setattr(namespace["rumc"], "compile", lambda *_a, **_kw: forward)
    result = bench(reps=4, warmup=1)
    assert result["status"] == "MET"
    assert result["n"] == 4
    assert (result["median_ms"], result["iqr_ms"]) == (5.0, 0.0)
    assert mode == 1


def test_p7_reports_one_workloads_stats(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    bench = runpy.run_path(str(ROOT / "benches/run_benches.py"))["_bench_p7"]
    # Monotonic clock with flat 10 ms intervals alternating with 2/8 ms.
    clock = accumulate(
        cycle((0, 10_000_000, 0, 2_000_000, 0, 10_000_000, 0, 8_000_000))
    )
    monkeypatch.setitem(
        bench.__globals__, "time", SimpleNamespace(perf_counter_ns=lambda: next(clock))
    )
    result = bench(reps=4, warmup=0)
    parity, add = result["parity_500"], result["add_250_300"]
    assert parity["median_ms"] > add["median_ms"]
    assert parity["iqr_ms"] < add["iqr_ms"]
    assert (result["median_ms"], result["iqr_ms"]) == (
        parity["median_ms"], parity["iqr_ms"]
    )
