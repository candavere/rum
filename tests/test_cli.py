"""Exercise installed command behavior and the reference interpreter boundary."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import rumc
from rumc.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_check_without_torch() -> None:
    command = [
        sys.executable,
        "-c",
        (
            "import sys; import rumc; assert 'torch' not in sys.modules; "
            "assert rumc.evaluate(rumc.check('def k : Bool = true')) == rumc.VTrue(); "
            "assert 'torch' not in sys.modules"
        ),
    ]
    subprocess.run(command, check=True)


def test_cli_program() -> None:
    command = [sys.executable, "-m", "rumc", "check", str(EXAMPLES / "identity.rum")]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    assert result.stdout.strip() == "identity: Bool -> Bool"
    assert not result.stderr


def test_cli_format(capsys: pytest.CaptureFixture[str]) -> None:
    source = EXAMPLES / "apply.rum"
    assert main(["format", str(source)]) == 0
    assert rumc.parse(capsys.readouterr().out) == rumc.parse(
        source.read_text(encoding="utf-8")
    )


def test_bad_source(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "unused.rum"
    path.write_text("def f : Bool -> Bool = fun x: Bool. true", encoding="utf-8")
    assert main(["check", str(path)]) == 1
    err = capsys.readouterr().err
    assert "R0202" in err and str(path) in err and "hint" in err


@pytest.mark.parametrize(
    ("example", "args", "expected"),
    [
        ("identity", ["true"], [1, 0]),
        ("identity", ["false"], [0, 1]),
        ("identity", ["[0.125,0.875]", "--dtype", "float64"], [0.125, 0.875]),
        ("identity", ["[[0.5,0.5],[1,0],[0,1]]"], [[0.5, 0.5], [1, 0], [0, 1]]),
        ("apply", ["[[0,1],[1,0]]", "true"], [0, 1]),
        ("closed", [], [0, 1]),
    ],
)
def test_run(
    example: str, args: list[str], expected: object, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", str(EXAMPLES / (example + ".rum")), *args]) == 0
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize(
    "value", ["null", "[true,false]", "[NaN,0]", "[1,2,3]", "[[1],[0,2]]"]
)
def test_bad_input(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(EXAMPLES / "identity.rum"), value]) == 1
    streams = capsys.readouterr()
    assert streams.err and not streams.out and "Traceback" not in streams.err


def test_list_ops(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lir", str(EXAMPLES / "apply.rum")]) == 0
    assert capsys.readouterr().out.strip()


def test_public_api() -> None:
    assert all(getattr(rumc, key) is not None for key in rumc.__all__)
    assert callable(rumc.encode) and callable(rumc.decode)
    assert callable(rumc.compile) and callable(rumc.evaluate)


def test_cli_certificate() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "rumc", "certify", str(EXAMPLES / "identity.rum")],
        text=True,
        capture_output=True,
        check=True,
    )
    certificate = json.loads(result.stdout)
    assert certificate["status"] == "valid"
    assert certificate["proof"] == "paper_and_tests"
