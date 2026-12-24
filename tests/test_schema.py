"""JSON Schema drift check and validation of emitted Layout and TIR JSON."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import jsonschema
import pytest
import rumc

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "rum-ir.schema.json"
EXAMPLES = sorted((ROOT / "examples").glob("*.rum"))


def _generate_schema() -> str:
    proc = subprocess.run(
        ["cargo", "run", "--quiet", "-p", "rumc", "--bin", "emit_schema"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_schema_drift() -> None:
    assert SCHEMA_PATH.is_file(), f"missing {SCHEMA_PATH}"
    expected = _generate_schema()
    actual = SCHEMA_PATH.read_text(encoding="utf-8")
    assert actual == expected, "schema drift detected; regenerate schema/rum-ir.schema.json"


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.name)
def test_emitted_layout_and_tir_validate_against_schema(example: Path) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    src = example.read_text(encoding="utf-8")
    typed = rumc.check(src)
    layout = rumc.make_layout(typed)
    tir_payload = json.loads(rumc._core.tir_json(typed))
    layout_payload = json.loads(rumc._core.layout_json(layout))
    validator.validate(tir_payload)
    validator.validate(layout_payload)
