"""Performance benchmark suite covering P1 through P7."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(1, str(ROOT / "tests"))

import rumc
import torch
from rumc.diagnostics import check_compile
from tolerances import tolerance_for

_NAT_LINK = """extern h : Vec[4] -> Vec[4]
def repeat : Nat -> Vec[4] -> Vec[4] =
  fun n: Nat. fun x: Vec[4]. iter n { zero => x ; succ y => h y }"""


def _summary_ms(samples_ns: list[int]) -> dict[str, float]:
    ms = [s / 1e6 for s in samples_ns]
    med = float(statistics.median(ms))
    qs = statistics.quantiles(ms, n=4, method="inclusive") if len(ms) >= 4 else [med, med, med]
    return {
        "median_ms": round(med, 4),
        "iqr_ms": round(float(qs[2] - qs[0]), 4),
        "q1_ms": round(float(qs[0]), 4),
        "q3_ms": round(float(qs[2]), 4),
        "min_ms": round(float(min(ms)), 4),
        "max_ms": round(float(max(ms)), 4),
        "n": len(ms),
    }


def _run_cmd(cmd: list[str], timeout: int = 5) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return out.stdout.strip() if out.returncode == 0 else "unavailable"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _environment() -> dict[str, Any]:
    mem_total = 0
    mem_avail = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail = int(line.split()[1])
    gpu_info = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]
    )
    win_host = _run_cmd(["cmd.exe", "/c", "ver"])
    if win_host == "unavailable":
        win_host = _run_cmd(["/mnt/c/Windows/System32/cmd.exe", "/c", "ver"])
    return {
        "utc_timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": _run_cmd(["git", "rev-parse", "HEAD"]),
        "git_tree": _run_cmd(["git", "rev-parse", "HEAD^{tree}"]),
        "windows_host": win_host,
        "wsl_kernel": platform.release(),
        "gpu_info": gpu_info,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_kb": mem_total,
        "mem_available_kb": mem_avail,
    }


def _build_chain_program(steps: int) -> str:
    # Each step wraps the inner Bool expression with `(fun x: Bool. x) (...)`.
    # In AST/TIR, each wrapper contributes 3 nodes (App, Fun, Var) plus the leaf True.
    expr = "true"
    for _ in range(steps):
        expr = f"(fun x: Bool. x) ({expr})"
    return f"def chain : Bool = {expr}"


def _bench_p1(reps: int, warmup: int) -> dict[str, Any]:
    sizes = [1000, 2500, 5000, 10000]
    curves: list[dict[str, Any]] = []
    target_stats: dict[str, float] = {}
    for target_nodes in sizes:
        steps = max(1, (target_nodes - 1) // 3)
        src = _build_chain_program(steps)
        actual_nodes = steps * 3 + 1
        for _ in range(warmup):
            ast = rumc.parse(src, filename="bench.rum")
            typed = rumc.check(ast)
            rumc.make_layout(typed)
        parse_s: list[int] = []
        check_s: list[int] = []
        layout_s: list[int] = []
        total_s: list[int] = []
        for _ in range(reps):
            # Collect cyclic garbage from prior iterations outside the timed window.
            gc.collect()
            t0 = time.perf_counter_ns()
            ast = rumc.parse(src, filename="bench.rum")
            t1 = time.perf_counter_ns()
            typed = rumc.check(ast)
            t2 = time.perf_counter_ns()
            lay = rumc.make_layout(typed)
            t3 = time.perf_counter_ns()
            parse_s.append(t1 - t0)
            check_s.append(t2 - t1)
            layout_s.append(t3 - t2)
            total_s.append(t3 - t0)
            del ast, typed, lay
        stats = _summary_ms(total_s)
        curves.append(
            {
                "target_nodes": target_nodes,
                "actual_nodes": actual_nodes,
                "parse": _summary_ms(parse_s),
                "check": _summary_ms(check_s),
                "layout": _summary_ms(layout_s),
                **stats,
            }
        )
        if target_nodes == 10000:
            target_stats = stats
    ratio = curves[-1]["median_ms"] / max(curves[0]["median_ms"], 1e-6)
    ratio_5k_10k = curves[-1]["median_ms"] / max(curves[-2]["median_ms"], 1e-6)
    return {
        "id": "P1",
        "metric": "Rust parse+check+layout (10,000 nodes)",
        "target": "< 100 ms (linear in program size)",
        "limiter": "compute",
        "median_ms": target_stats["median_ms"],
        "iqr_ms": target_stats["iqr_ms"],
        "q1_ms": target_stats["q1_ms"],
        "q3_ms": target_stats["q3_ms"],
        "scale_10x_ratio": round(ratio, 3),
        "scale_5k_to_10k_ratio": round(ratio_5k_10k, 3),
        "curves": curves,
        "status": "MET" if target_stats["median_ms"] < 100.0 and ratio <= 12.0 else "MISSED",
    }


def _bench_p2(reps: int, warmup: int) -> dict[str, Any]:
    probe = (
        "import sys, time; "
        f"sys.path.insert(0, {str(ROOT / 'python')!r}); "
        "t0 = time.perf_counter_ns(); "
        "import rumc; "
        "t1 = time.perf_counter_ns(); "
        "assert 'torch' not in sys.modules, 'torch imported during import rumc'; "
        "print(t1 - t0)"
    )
    for _ in range(warmup):
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
        _ = out.stdout
    samples: list[int] = []
    for _ in range(reps):
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
        samples.append(int(out.stdout.strip()))
    stats = _summary_ms(samples)
    return {
        "id": "P2",
        "metric": "import rumc excluding torch",
        "target": "< 300 ms",
        "limiter": "launch overhead",
        **stats,
        "status": "MET" if stats["median_ms"] < 300.0 else "MISSED",
    }


def _bench_p3(reps: int, warmup: int) -> dict[str, Any]:
    assert torch.cuda.is_available(), "P3 requires CUDA"
    src = (ROOT / "examples" / "direct.rum").read_text(encoding="utf-8")
    torch.manual_seed(0)
    hole = torch.nn.Linear(784, 784, bias=False).cuda().eval()
    compiled = rumc.link(src, {"to_one": hole}, device="cuda", dtype=torch.float32).eval()
    b = torch.rand((128, 2), device="cuda", dtype=torch.float32)
    b = b / b.sum(-1, keepdim=True)
    x = torch.randn((128, 784), device="cuda", dtype=torch.float32)

    with torch.no_grad():
        for _ in range(max(warmup, 50)):
            warm_comp = compiled(b, x)
            warm_hand = b[:, 0:1] * x + b[:, 1:2] * hole(x)
        rtol, atol = tolerance_for(x.dtype)
        torch.testing.assert_close(warm_comp, warm_hand, rtol=rtol, atol=atol)
        del warm_comp, warm_hand
        torch.cuda.synchronize()

        comp_samples: list[int] = []
        hand_samples: list[int] = []
        for i in range(reps):
            # Alternate order so dynamic GPU clock ramps do not bias either side.
            if i % 2 == 0:
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _ = compiled(b, x)
                torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
                torch.cuda.synchronize()
                t2 = time.perf_counter_ns()
                _ = b[:, 0:1] * x + b[:, 1:2] * hole(x)
                torch.cuda.synchronize()
                t3 = time.perf_counter_ns()
            else:
                torch.cuda.synchronize()
                t2 = time.perf_counter_ns()
                _ = b[:, 0:1] * x + b[:, 1:2] * hole(x)
                torch.cuda.synchronize()
                t3 = time.perf_counter_ns()
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _ = compiled(b, x)
                torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
            comp_samples.append(t1 - t0)
            hand_samples.append(t3 - t2)

    comp = _summary_ms(comp_samples)
    hand = _summary_ms(hand_samples)
    ratio = comp["median_ms"] / max(hand["median_ms"], 1e-6)
    return {
        "id": "P3",
        "metric": "Direct if batch 128 CUDA vs handwritten",
        "target": "<= 1.25x handwritten",
        "limiter": "launch overhead",
        "median_ms": comp["median_ms"],
        "iqr_ms": comp["iqr_ms"],
        "handwritten_median_ms": hand["median_ms"],
        "handwritten_iqr_ms": hand["iqr_ms"],
        "ratio": round(ratio, 4),
        "n": reps,
        "status": "MET" if ratio <= 1.25 else "MISSED",
    }


def _bench_p4(reps: int, warmup: int) -> dict[str, Any]:
    assert torch.cuda.is_available(), "P4 requires CUDA"
    src = "def f:Nat->Bool->Bool = fun n:Nat. fun x:Bool. iter n {zero=>x;succ y=>if y then false else true}"
    mod = rumc.compile(src, device="cuda", dtype=torch.float32)
    x = torch.tensor([0.75, 0.25], device="cuda", dtype=torch.float32).expand(8, 2)
    inputs = [
        torch.full((8, length), 1.0 / length, device="cuda", dtype=torch.float32)
        for length in (1, 3, 7, 32, 64)
    ]
    sync_errors = 0
    samples: list[int] = []
    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("default")
        for i in range(warmup + reps):
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            t0 = time.perf_counter_ns()
            try:
                for n in inputs:
                    mod(n, x)
            except RuntimeError as exc:
                if "synchronizing CUDA operation" not in str(exc):
                    raise
                sync_errors += 1
                break
            torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - t0
            if i >= warmup:
                samples.append(elapsed)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    stats = _summary_ms(samples) if samples else {"median_ms": -1.0, "iqr_ms": -1.0, "n": 0}
    return {
        "id": "P4",
        "metric": "CUDA zero-sync forward (Nat lengths 1,3,7,32,64)",
        "target": "0 host-device syncs",
        "limiter": "launch overhead",
        **stats,
        "sync_errors": sync_errors,
        "status": "MET" if sync_errors == 0 and len(samples) == reps else "MISSED",
    }


def _hole_for(kind: str) -> torch.nn.Module:
    nn = torch.nn
    if kind == "linear":
        return nn.Linear(4, 4)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    return nn.Sequential(
        nn.Unflatten(1, (1, 2, 2)),
        nn.Conv2d(1, 2, 1),
        nn.ReLU(),
        nn.Conv2d(2, 1, 1),
        nn.Flatten(),
    )


def _bench_p5(reps: int, warmup: int) -> dict[str, Any]:
    assert torch.cuda.is_available(), "P5 requires CUDA"
    torch._dynamo.reset()
    guard_src = """def guard : Bool -> Bool -> Bool =
  fun h: Bool. fun g: Bool. if h then (if g then false else false) else g"""
    compiled_mod = rumc.compile(guard_src, device="cuda", dtype=torch.float32)
    b = torch.tensor([[0.25, 0.75]], device="cuda", dtype=torch.float32)
    g = torch.tensor([[0.5, 0.5]], device="cuda", dtype=torch.float32)
    check_compile(compiled_mod, b, g)
    c_guard = torch.compile(compiled_mod, fullgraph=True)
    e_guard = torch.export.export(compiled_mod, (b, g)).module()
    _ = c_guard(b, g)
    _ = e_guard(b, g)

    all_ok = True
    for kind in ("linear", "mlp", "conv"):
        torch._dynamo.reset()
        model = rumc.link(_NAT_LINK, {"h": _hole_for(kind)}, device="cuda").eval()
        c_mod = torch.compile(model, fullgraph=True, dynamic=False)
        for length in (1, 3, 7):
            count = torch.full((2, length), 1.0 / length, device="cuda", dtype=torch.float32)
            x = torch.linspace(0.0, 1.0, 8, device="cuda", dtype=torch.float32).reshape(2, 4)
            check_compile(model, count, x)
            exported = torch.export.export(model, (count, x)).module()
            _ = c_mod(count, x)
            _ = exported(count, x)

    # Time steady-state compiled + exported execution on CUDA across reps.
    samples: list[int] = []
    model = rumc.link(_NAT_LINK, {"h": _hole_for("linear")}, device="cuda").eval()
    c_mod = torch.compile(model, fullgraph=True, dynamic=False)
    count = torch.full((2, 7), 1.0 / 7.0, device="cuda", dtype=torch.float32)
    x = torch.linspace(0.0, 1.0, 8, device="cuda", dtype=torch.float32).reshape(2, 4)
    exported = torch.export.export(model, (count, x)).module()
    for _ in range(warmup):
        _ = c_mod(count, x)
        _ = exported(count, x)
    torch.cuda.synchronize()
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        _ = c_mod(count, x)
        _ = exported(count, x)
        torch.cuda.synchronize()
        t1 = time.perf_counter_ns()
        samples.append(t1 - t0)

    class BreakingHole(torch.nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            torch._dynamo.graph_break()
            return inp

    broken = rumc.link(_NAT_LINK, {"h": BreakingHole()}, device="cuda").eval()
    try:
        check_compile(broken)
        all_ok = False
    except rumc.RumLinkError as exc:
        if "hole h" not in exc.message:
            all_ok = False

    torch._dynamo.reset()
    stats = _summary_ms(samples)
    return {
        "id": "P5",
        "metric": "torch.compile(fullgraph=True) + torch.export + check_compile on CUDA",
        "target": "all succeed; breaking hole named",
        "limiter": "compute",
        **stats,
        "all_passed": all_ok,
        "status": "MET" if all_ok else "MISSED",
    }


def _bench_p6(reps: int, warmup: int) -> dict[str, Any]:
    wide_src = "def w : (Bool -> Bool -> Bool -> Bool -> Bool) -> Bool = fun f: Bool -> Bool -> Bool -> Bool -> Bool. f true true true true"
    nat_src = "def n : Nat = 10"
    ops_src = "def i : Bool -> Bool = fun x: Bool. x"

    checks = (
        (lambda: rumc.compile(wide_src, max_dense_elems=8), "R0402"),
        (lambda: rumc.compile(nat_src, max_nat_support=4), "R0404"),
        (lambda: rumc.compile(ops_src, max_plan_ops=1), "R0405"),
    )

    def run_once() -> bool:
        ok = True
        for compile_case, code in checks:
            try:
                compile_case()
            except rumc.RumError as exc:
                if exc.code != code:
                    ok = False
            else:
                ok = False
        return ok

    ok = True
    for _ in range(warmup):
        ok = run_once() and ok
    samples: list[int] = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        ok = run_once() and ok
        t1 = time.perf_counter_ns()
        samples.append(t1 - t0)
    stats = _summary_ms(samples)
    return {
        "id": "P6",
        "metric": "Budget enforcement (R0402/R0404/R0405)",
        "target": "clean compile/shape failure, no OOM",
        "limiter": "compute",
        **stats,
        "all_enforced": ok,
        "status": "MET" if ok else "MISSED",
    }


def _bench_p7(reps: int, warmup: int) -> dict[str, Any]:
    parity_src = (
        "def p500 : Bool = (fun n: Nat. iter n { zero => false ; succ bit => if bit then false else true }) 500"
    )
    add_src = (
        "def a250_300 : Nat = (fun n: Nat. fun m: Nat. iter n { zero => m ; succ total => succ total }) 250 300"
    )

    def sample(src: str, expected: torch.Tensor) -> int:
        t0 = time.perf_counter_ns()
        out = rumc.compile(src)()
        elapsed = time.perf_counter_ns() - t0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        return elapsed

    def scaling(src: str, expected: torch.Tensor) -> dict[str, float]:
        for _ in range(warmup):
            sample(src, expected)
        return _summary_ms([sample(src, expected) for _ in range(min(reps, 30))])

    expected_p = torch.tensor([0.0, 1.0])
    expected_a = torch.zeros(551)
    expected_a[-1] = 1.0
    for _ in range(warmup):
        sample(parity_src, expected_p)
        sample(add_src, expected_a)

    parity_samples: list[int] = []
    add_samples: list[int] = []
    for _ in range(reps):
        parity_samples.append(sample(parity_src, expected_p))
        add_samples.append(sample(add_src, expected_a))

    scaling_parity: list[dict[str, Any]] = []
    for n in (50, 100, 200, 400, 500):
        src = f"def pn : Bool = (fun n: Nat. iter n {{ zero => false ; succ bit => if bit then false else true }}) {n}"
        expected = torch.tensor([float(n % 2), float(1 - n % 2)])
        scaling_parity.append({"input_n": n, **scaling(src, expected)})

    scaling_add: list[dict[str, Any]] = []
    for n, m in ((50, 50), (100, 100), (150, 150), (200, 250), (250, 300)):
        src = f"def anm : Nat = (fun n: Nat. fun m: Nat. iter n {{ zero => m ; succ total => succ total }}) {n} {m}"
        expected = torch.zeros(n + m + 1)
        expected[-1] = 1.0
        scaling_add.append({"input_n": n, "input_m": m, "total": n + m, **scaling(src, expected)})

    p_stats = _summary_ms(parity_samples)
    a_stats = _summary_ms(add_samples)
    slower = max(p_stats, a_stats, key=lambda row: row["median_ms"])
    met = p_stats["median_ms"] < 100.0 and a_stats["median_ms"] < 100.0
    return {
        "id": "P7",
        "metric": "Closed Nat parity(500) and add(250, 300) compile+run CPU",
        "target": "each < 100 ms (linear in n)",
        "limiter": "compute",
        "median_ms": slower["median_ms"],
        "iqr_ms": slower["iqr_ms"],
        "parity_500": p_stats,
        "add_250_300": a_stats,
        "scaling_parity": scaling_parity,
        "scaling_add": scaling_add,
        "status": "MET" if met else "MISSED",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "full"), default="full")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.reps < 30:
        parser.error("--reps must be at least 30")

    env = _environment()
    if not env["cuda_available"]:
        raise RuntimeError("benchmark suite P3/P4/P5 require CUDA")

    results = [
        _bench_p1(args.reps, args.warmup),
        _bench_p2(args.reps, args.warmup),
        _bench_p3(args.reps, args.warmup),
        _bench_p4(args.reps, args.warmup),
        _bench_p5(args.reps, args.warmup),
        _bench_p6(args.reps, args.warmup),
        _bench_p7(args.reps, args.warmup),
    ]
    payload = {"mode": args.mode, "reps": args.reps, "warmup": args.warmup, "environment": env, "benchmarks": results}

    print(f"{'ID':<4} {'Metric':<56} {'Median(ms)':>10} {'IQR(ms)':>9} {'Limiter':<16} {'Status':<6}")
    for row in results:
        print(
            f"{row['id']:<4} {row['metric'][:56]:<56} "
            f"{row['median_ms']:>10.4f} {row['iqr_ms']:>9.4f} "
            f"{row['limiter']:<16} {row['status']:<6}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    met = {row["id"] for row in results if row["status"] == "MET"}
    return int(args.mode == "check" and not {"P4", "P5"} <= met)


if __name__ == "__main__":
    raise SystemExit(main())
