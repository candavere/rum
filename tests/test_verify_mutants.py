"""Exercise the mutation reports as the weekly job reads them."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
RULE = """[[equivalent]]
file = "lexer.rs"
function = "token"
replacement = "replace + with *"
source = "let n = start + 1;"
category = "equivalent"
reason = "The first digit already contributed to the length."
"""


def evidence(root, *, wrong=False, baseline="Success", category="equivalent"):
    root.mkdir(exist_ok=True)
    (root / "rules.toml").write_text(RULE.replace('"equivalent"', f'"{category}"'))
    inventory = []
    rows = [{"scenario": "Baseline", "summary": baseline}]
    for i, var in enumerate(("n", "other"), 1):
        name = f"lexer.rs:{i}:15: replace + with * in token"
        mutant = {
            "name": name,
            "file": "lexer.rs",
            "replacement": "*",
            "span": {"start": {"line": i, "column": 15}},
        }
        inventory.append(dict(mutant, diff=f"-let {var} = start + 1;\n"))
        missed = i == (2 if wrong else 1)
        rows.append(
            {
                "scenario": {"Mutant": mutant},
                "summary": "MissedMutant" if missed else "CaughtMutant",
            }
        )
        (root / ("missed.txt" if missed else "caught.txt")).write_text(name + "\n")
    for filename in ("unviable.txt", "timeout.txt"):
        (root / filename).touch()
    (root / "mutants.json").write_text(json.dumps(inventory))
    (root / "log").mkdir(exist_ok=True)
    for row in rows:
        failed = row["summary"] == "CaughtMutant"
        row["phase_results"] = [
            {"phase": "Build", "process_status": "Success"},
            {"phase": "Test", "process_status": {"Failure": 101} if failed else "Success"},
        ]
        if failed:
            name = row["scenario"]["Mutant"]["name"]
            row["log_path"] = "log/caught.log"
            (root / row["log_path"]).write_text(
                f"\n*** {name}\n"
                "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; "
                "0 filtered out; finished in 0.00s\n\n"
                "error: test failed, to rerun pass `--lib`\n\n"
                "*** result: Failure(101)\n"
            )
    result = {
        "total_mutants": 2,
        "caught": 1,
        "missed": 1,
        "timeout": 0,
        "unviable": 0,
        "outcomes": rows,
        "end_time": "2026-12-31T00:00:00Z",
    }
    (root / "outcomes.json").write_text(json.dumps(result))


def verify(root):
    return subprocess.run(
        [
            sys.executable,
            TOOLS / "verify_mutants.py",
            "--mutants-dir",
            root,
            "--equivalent",
            root / "rules.toml",
        ],
        check=False,
    ).returncode


def test_exemption_selects_only_its_operation(tmp_path):
    evidence(tmp_path)
    assert verify(tmp_path) == 0
    evidence(tmp_path, wrong=True)
    assert verify(tmp_path) != 0


def test_ambiguous_exemption(tmp_path):
    evidence(tmp_path)
    (tmp_path / "rules.toml").write_text(
        RULE.replace('source = "let n = start + 1;"', "")
    )
    assert verify(tmp_path) != 0


def test_incomplete_inventory(tmp_path):
    evidence(tmp_path)
    (tmp_path / "timeout.txt").unlink()
    assert verify(tmp_path) != 0


def test_false_kill(tmp_path):
    evidence(tmp_path)
    path = tmp_path / "outcomes.json"
    result = json.loads(path.read_text())
    result["outcomes"][-1]["phase_results"][-1]["process_status"] = "Success"
    path.write_text(json.dumps(result))
    assert verify(tmp_path) != 0


@pytest.mark.parametrize("defect", ["abnormal", "wrong_name", "escape", "symlink", "step_order", "missing"])
def test_caught_requires_completed_named_log(tmp_path, defect):
    evidence(tmp_path)
    path = tmp_path / "outcomes.json"
    result = json.loads(path.read_text())
    row = result["outcomes"][-1]
    log = tmp_path / row["log_path"]
    if defect == "abnormal":
        log.write_text(log.read_text().split("test result:", 1)[0] + "*** result: Failure(101)\n")
    elif defect == "wrong_name":
        log.write_text(log.read_text().replace(row["scenario"]["Mutant"]["name"], "another mutant"))
    elif defect in ("escape", "symlink"):
        outside = tmp_path / "outside.log"
        outside.write_text(log.read_text())
        if defect == "escape":
            row["log_path"] = outside.name
        else:
            log.unlink()
            log.symlink_to(outside)
    elif defect == "step_order":
        row["phase_results"][-1]["phase"] = "Build"
    else:
        log.unlink()
    path.write_text(json.dumps(result))
    assert verify(tmp_path) != 0


def test_unviable_requires_compiler_rejection(tmp_path):
    evidence(tmp_path)
    path = tmp_path / "outcomes.json"
    report = json.loads(path.read_text())
    row = report["outcomes"][-1]
    name = row["scenario"]["Mutant"]["name"]
    row["summary"] = "Unviable"
    row["phase_results"] = [{"phase": "Build", "process_status": {"Failure": 101}}]
    report.update(caught=0, unviable=1)
    path.write_text(json.dumps(report))
    (tmp_path / "caught.txt").write_text("")
    (tmp_path / "unviable.txt").write_text(name + "\n")
    log = tmp_path / row["log_path"]
    rejection = (
        f"\n*** {name}\n"
        "error[E0277]: the trait bound is not satisfied\n"
        "  --> lexer.rs:2:15\n"
        "error: could not compile `rumc` (lib) due to 1 previous error\n"
        "  process didn't exit successfully: `/toolchain/bin/rustc --crate-name rumc "
        "--edition=2021 crates/rumc-core/src/lib.rs --error-format=json` (exit status: 1)\n"
        "\n*** result: Failure(101)\n"
    )
    log.write_text(rejection)
    assert verify(tmp_path) == 0
    for bad in (
        rejection.replace("error[E0277]", "error[E0463]"),
        rejection.replace("--> lexer.rs", "--> dependency.rs"),
        rejection.replace("due to 1 previous error", "because the disk is full"),
        rejection.replace("(exit status: 1)", "(signal: 9, SIGKILL)"),
        rejection.replace(
            "/toolchain/bin/rustc --crate-name rumc", "/bin/false --crate-name rumc"
        ),
        rejection.replace("--crate-name rumc ", "--crate-name dependency "),
        rejection.replace("*** result:", "error: out of memory\n*** result:"),
    ):
        log.write_text(bad)
        assert verify(tmp_path) != 0
    log.write_text(rejection)
    assert verify(tmp_path) == 0


def test_interrupted_run(tmp_path):
    evidence(tmp_path)
    path = tmp_path / "outcomes.json"
    result = json.loads(path.read_text())
    result["end_time"] = None
    path.write_text(json.dumps(result))
    assert verify(tmp_path) != 0


def test_swapped_results(tmp_path):
    evidence(tmp_path)
    missed, caught = tmp_path / "missed.txt", tmp_path / "caught.txt"
    a, b = missed.read_text(), caught.read_text()
    missed.write_text(b)
    caught.write_text(a)
    assert verify(tmp_path) != 0


def test_failed_baseline(tmp_path):
    evidence(tmp_path, baseline="Failure")
    assert verify(tmp_path) != 0


def test_unknown_category(tmp_path):
    evidence(tmp_path, category="pending")
    assert verify(tmp_path) != 0


@pytest.mark.parametrize(
    "code,prior,wrong,expected,memory,jobs",
    [
        (2, 0, False, 0, None, None),
        (2, 0, True, 2, None, None),
        (2, 7, False, 7, None, None),
        (3, 0, False, 3, None, None),
        (4, 0, False, 4, None, None),
        (2, 0, None, 2, None, None),
        (2, 0, False, 2, "exit 1", None),
        (2, 0, False, 2, "true", None),
        (2, 0, False, 2, "echo invalid", None),
        (2, 0, False, 2, "echo 4194303", None),
        (2, 0, False, 0, None, "1"),
        (2, 0, False, 2, None, "0"),
        (2, 0, False, 2, None, "5"),
        (2, 0, False, 2, None, "-1"),
        (2, 0, False, 2, None, ""),
        (2, 0, False, 2, None, "text"),
    ],
)
def test_weekly_exit(tmp_path, code, prior, wrong, expected, memory, jobs):
    # Run the real shell and verifier. Substitute only the expensive jobs.
    tools = tmp_path / "tools"
    tools.mkdir()
    (tmp_path / "lean").mkdir()
    (tools / "run_lean_mutants.sh").touch()
    for file in ("run_weekly.sh", "verify_mutants.py"):
        shutil.copyfile(TOOLS / file, tools / file)
    data = tmp_path / "data"
    evidence(data, wrong=wrong)
    shutil.copyfile(data / "rules.toml", tools / "equivalent_mutants.toml")
    if wrong is None:
        old = tmp_path / "results/cargo-mutants/mutants.out"
        shutil.copytree(data, old)
        os.utime(old / "outcomes.json", (4102444800, 4102444800))
    commands = {
        "git": "echo test",
        "taskset": "exit 0",
        "cargo": 'printf "%s\\n" "$@" > cargo-argv\n'
        + (
            'mkdir -p "$output"; cp -r data "$output/mutants.out"\n'
            if wrong is not None
            else ""
        )
        + f"exit {code}",
        "uv": f'if [[ "$4" == tools/verify_mutants.py ]]; then shift 3; exec "{sys.executable}" "$@"; fi\nexit {prior}',
    }
    if memory is not None:
        commands["awk"] = memory
    else:
        commands["awk"] = "echo 4194304"
    for name, script in commands.items():
        executable = tmp_path / name
        executable.write_text('#!/bin/bash\noutput="${!#}"\n' + script + "\n")
        executable.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUM_LOCK_DIR": str(tmp_path),
        "RUM_WEEKLY_SKIP_FUZZ": "1",
    }
    if jobs is not None:
        env["RUM_MUTANT_JOBS"] = jobs
    report_path = tmp_path / "results/weekly-diagnostic-timings.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text('{"scope":"diagnostic","exit":0}')
    result = subprocess.run(
        ["bash", tools / "run_weekly.sh"], cwd=tmp_path, env=env, check=False
    )
    report = json.loads(report_path.read_text())
    argv_path = tmp_path / "cargo-argv"
    if jobs not in (None, "1", "2", "3", "4"):
        assert result.returncode == 2
        assert report == {"scope": "diagnostic", "exit": 0}
        assert not argv_path.exists()
        assert not (tmp_path / "rum-schedule.lock").exists()
        return
    assert report["scope"] == "diagnostic"
    assert not (tmp_path / "results/weekly-timings.json").exists()
    assert result.returncode == report["exit"] == expected
    codes = {row["stage"]: row["exit"] for row in report["stages"]}
    if memory is not None:
        assert report["state"] == "memory-abort"
        assert report["abort_reason"]
        assert codes == {"python_mutants": 2}
        assert not argv_path.exists()
        return
    argv = argv_path.read_text().splitlines()
    assert argv[:3] == ["mutants", "--package", "rumc"]
    assert "--jobs" in argv
    pos = argv.index("--jobs")
    assert argv[pos + 1 : pos + 2] == [jobs if jobs is not None else "4"]
    assert report["state"] == "finished"
    assert report["abort_reason"] is None
    assert codes["cargo_mutants_rumc_core"] == code
    assert (codes["verify_mutants"] == 0) == (wrong is False and code == 2)


@pytest.mark.parametrize("kani_exit", [0, 7])
def test_nightly_checks_kani(tmp_path, kani_exit):
    tools = tmp_path / "tools"
    tools.mkdir()
    shutil.copyfile(TOOLS / "run_weekly.sh", tools / "run_weekly.sh")
    (tmp_path / "crates/rumc-core/fuzz").mkdir(parents=True)
    commands = {
        "git": "echo test",
        "awk": "echo 4194304",
        "uv": "exit 0",
        "cargo": (
            f'if [[ "$*" == "kani -p rumc --output-format terse" ]]; then exit {kani_exit}; fi\n'
            'if [[ "$1" == fuzz ]]; then exit 0; fi\n'
            "exit 99"
        ),
    }
    for name, script in commands.items():
        executable = tmp_path / name
        executable.write_text("#!/bin/bash\n" + script + "\n")
        executable.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUM_LOCK_DIR": str(tmp_path),
        "RUM_FUZZ_SECONDS": "1",
    }
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; run_nightly', "nightly", tools / "run_weekly.sh"],
        cwd=tmp_path, env=env, check=False,
    )
    path = tmp_path / "results/nightly-diagnostic-timings.json"
    report = json.loads(path.read_text())
    assert report["scope"] == "diagnostic"
    assert report["state"] == "finished"
    assert result.returncode == report["exit"] == kani_exit
    assert {row["stage"]: row["exit"] for row in report["stages"]} == {
        "hypothesis_nightly": 0,
        "z3_size_9": 0,
        "kani": kani_exit,
        "fuzz_parse_1s": 0,
        "fuzz_check_1s": 0,
    }


@pytest.mark.parametrize(
    "script,command",
    [
        ("run_kani_mutants.py", ["cargo", "kani"]),
        ("run_rust_frontend_mutants.py", ["cargo", "test"]),
        ("run_smt_mutants.py", ["maturin", "develop"]),
    ],
    ids=["kani", "frontend", "smt"],
)
@pytest.mark.parametrize(
    "requested,expected",
    [
        (None, "8"),
        ("1", "1"),
        ("9", "8"),
        ("0", None),
        ("-1", None),
        ("", None),
        ("text", None),
    ],
)
def test_mutant_job_limit(monkeypatch, tmp_path, script, command, requested, expected):
    if requested is None:
        monkeypatch.delenv("CARGO_BUILD_JOBS", raising=False)
    else:
        monkeypatch.setenv("CARGO_BUILD_JOBS", requested)

    smt = command[0] == "maturin"
    run = runpy.run_path(str(TOOLS / script))["_run_mutant" if smt else "_run_one"]
    namespace = run.__globals__
    helpers = (
        ("_copy_sources", "_apply_mutant") if smt else ("_copy_workspace", "_apply_patch")
    )
    for helper in helpers:
        monkeypatch.setitem(namespace, helper, lambda *_: None)
    if not smt:
        monkeypatch.setitem(
            namespace, "_mem_available_kb", lambda: namespace["MIN_MEM_KB"]
        )

    class Captured(Exception):
        pass

    def capture(argv, *, env, **_kwargs):
        assert expected is not None
        assert argv[:2] == command
        assert env["CARGO_BUILD_JOBS"] == expected
        if smt:
            assert "-j" in argv
            pos = argv.index("-j")
            assert argv[pos + 1 : pos + 2] == [expected]
        raise Captured

    monkeypatch.setitem(namespace, "subprocess", SimpleNamespace(run=capture))
    mutant = namespace["MUTANTS"][0]
    if expected is None:
        with pytest.raises(
            ValueError, match="invalid literal for int|CARGO_BUILD_JOBS must be positive"
        ):
            run(mutant, tmp_path)
    else:
        with pytest.raises(Captured):
            run(mutant, tmp_path)


CALLER_JOB_CASES = [
    (None, "8"),
    ("1", "1"),
    ("8", "8"),
    ("9", None),
    ("0", None),
    ("-1", None),
    ("", None),
    ("text", None),
    ("01", None),
]


_VALID_AXIOMS = "\n".join(
    f"'Rum.{name}_pinned' depends on axioms: [propext, Classical.choice, Quot.sound]"
    for name in (
        "compile_correct_a", "compile_correct_b", "compile_multilinear",
        "compile_linking", "plan_replay_sound",
    )
)


def test_timed_check_axioms(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    check = runpy.run_path(str(TOOLS / "run_check_timings.py"))["_pinned_axioms"]
    assert check(_VALID_AXIOMS)
    assert not check(_VALID_AXIOMS.replace("Quot.sound", "sorryAx"))
    assert not check(_VALID_AXIOMS.rsplit("\n", 1)[0])
    assert not check(_VALID_AXIOMS + "\n" + _VALID_AXIOMS.splitlines()[0])
    assert not check(_VALID_AXIOMS.replace("plan_replay_sound", "unrelated"))
    assert not check(_VALID_AXIOMS + "\n'extra' depends on axioms: [sorryAx]")


@pytest.mark.parametrize("requested,expected", CALLER_JOB_CASES)
def test_timed_check_job_limit(monkeypatch, tmp_path, requested, expected):
    if requested is None:
        monkeypatch.delenv("CARGO_BUILD_JOBS", raising=False)
    else:
        monkeypatch.setenv("CARGO_BUILD_JOBS", requested)

    monkeypatch.syspath_prepend(str(TOOLS))
    jar = tmp_path / "tlc.jar"
    jar.touch()
    monkeypatch.setenv("RUM_TLC_JAR", str(jar))
    main = runpy.run_path(str(TOOLS / "run_check_timings.py"))["main"]
    namespace = main.__globals__
    monkeypatch.setitem(namespace, "ROOT", tmp_path)
    monkeypatch.setitem(
        namespace, "_mem_available_kb", lambda: namespace["MIN_MEM_KB"]
    )
    commands = []

    def capture(argv, *, cwd, env, check, text=False, capture_output=False):
        assert expected is not None
        assert cwd == tmp_path
        assert env["CARGO_BUILD_JOBS"] == expected
        assert env["RUM_PROFILE"] == "ci" and env["RUM_SMT_SIZE"] == "7"
        commands.append(argv)
        return subprocess.CompletedProcess(
            argv, 0, _VALID_AXIOMS if capture_output else None, ""
        )

    monkeypatch.setitem(namespace, "subprocess", SimpleNamespace(run=capture))
    path = tmp_path / "results/check-timings.json"
    if expected is None:
        assert main() == 2
        assert not commands and not path.exists()
    else:
        assert main() == 0
        assert commands
        report = json.loads(path.read_text())
        assert report["exit"] == 0
        assert [row["command"] for row in report["checks"]] == commands
        assert [row["check"] for row in report["checks"]] == [
            "cargo_fmt", "cargo_clippy", "cargo_test", "cargo_deny", "kani",
            "stub_drift", "schema_drift", "ruff", "pyright", "extension",
            "cuda_probe", "lean_oracle", "pytest_cpu", "lean_build",
            "check_statements", "check_axioms", "lean_diff", "tlc",
            "python_mutants", "kani_mutants", "smt_mutants", "rust_frontend_mutants",
            "lean_mutants", "pytest_cuda", "benches_check",
        ]
        assert not any(arg.startswith("--deselect") for cmd in commands for arg in cmd)
        assert sum("cd lean && lake --wfail build Rum" in cmd for cmd in commands) == 1


@pytest.mark.parametrize("requested,expected", CALLER_JOB_CASES)
def test_just_job_shell_commands(tmp_path, requested, expected):
    # Exercise shell statements, not Just's recipe dependency ordering.
    root = TOOLS.parent
    content = (root / "justfile").read_text()
    assert content.startswith("check:\n    uv run --no-sync python tools/run_check_timings.py\n\ncheck-timed: check\n")
    guards = []
    commands = []
    for line in content.splitlines():
        if not line[:1].isspace():
            continue
        statement = line.strip().removeprefix("@")
        words = statement.split()
        if words[:1] == ["case"] and "CARGO_BUILD_JOBS" in statement:
            guards.append(statement)
        if any(
            words[k : k + 2] in (["cargo", "clippy"], ["cargo", "test"])
            for k in range(len(words) - 1)
        ):
            commands.append(statement)
    assert len(guards) == 1 and commands
    script = "\n".join(
        [
            "set -e",
            'cargo() { printf "%s\\n" "${CARGO_BUILD_JOBS-}"; }',
            *guards,
            *commands,
        ]
    )
    env = {"PATH": str(tmp_path)}
    if requested is not None:
        env["CARGO_BUILD_JOBS"] = requested
    bash = shutil.which("bash")
    assert bash
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if expected is None:
        assert result.returncode == 2
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [expected] * len(commands)


@pytest.mark.parametrize("sparse", [False, True], ids=["inherited", "sparse-cap"])
def test_lean_mutant_affinity(tmp_path, sparse):
    source = (TOOLS / "run_lean_mutants.sh").read_text()
    resolvers = [
        line for line in source.splitlines() if line.startswith("LEAN_CPUS=")
    ]
    masks = re.findall(r'\btaskset\s+-c\s+(?:"[^"]+"|[^\s]+)', source)
    assert len(resolvers) == 1 and len(masks) == 3

    # Restrict only the disposable child. A synthetic sparse set tests the cap
    # even on small CI machines; the other case uses actual inherited affinity.
    cpu = max(os.sched_getaffinity(0))
    bash = shutil.which("bash")
    assert bash
    python_alias = 'python3() { "$TEST_PYTHON" "$@"; }'
    if sparse:
        python_alias = 'python3() { "$TEST_PYTHON" -c "$SYNTHETIC_CODE" "$2"; }'
    script = "\n".join(
        [
            "set -eu",
            python_alias,
            'taskset() { printf "%s\\n" "$2"; }',
            *resolvers,
            *masks,
        ]
    )
    narrow = (
        "import os,sys; os.sched_setaffinity(0,{int(sys.argv[1])}); "
        "os.execv(sys.argv[2],sys.argv[2:])"
    )
    result = subprocess.run(
        [
            sys.executable, "-c", narrow, str(cpu), bash,
            "--noprofile", "--norc", "-c", script,
        ],
        cwd=tmp_path,
        env={
            "PATH": str(tmp_path),
            "TEST_PYTHON": sys.executable,
            "SYNTHETIC_CODE": (
                "import os,sys; os.sched_getaffinity=lambda _: set(range(0,18,2)); "
                "exec(sys.argv[1])"
            ),
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    expected = "0,2,4,6,8,10,12,14" if sparse else str(cpu)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [expected] * 3
