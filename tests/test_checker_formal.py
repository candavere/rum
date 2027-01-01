"""Check formal dispatch without running Java or touching the target."""

import runpy
from pathlib import Path


def test_checker_dispatches_formal_before_mutations():
    root = Path(__file__).resolve().parents[1]
    commands = runpy.run_path(str(root / "tools" / "run_checks.py"))["commands"]
    formal = ["python", "tools/run_tlc.py", "--jar", "pinned.jar", "--out", "evidence"]
    plain = commands("cpu")
    assert not any("tools/run_tlc.py" in cmd for cmd in plain)
    scoped = commands("cpu", formal)
    assert scoped[:-2] == plain[:-1]
    assert scoped[-2] == formal and scoped[-1] == plain[-1]
    target = commands("cuda", formal)
    assert target[-3] == formal and target[-2] == plain[-1]
    assert "tests/test_cuda.py" in target[-1]


def test_checker_builds_lean_before_cpu_tests():
    root = Path(__file__).resolve().parents[1]
    commands = runpy.run_path(str(root / "tools" / "run_checks.py"))["commands"]
    build = ["bash", "-c", "cd lean && lake --wfail build rumlean"]
    for target in ("cpu", "cuda"):
        plan = commands(target)
        cpu = next(cmd for cmd in plan if "--ignore=tests/test_cuda.py" in cmd)
        assert plan.count(build) == 1
        assert plan.index(build) < plan.index(cpu)
