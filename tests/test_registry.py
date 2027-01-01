"""Construct registry ensuring every TirKind is accounted for across subsystems."""

from __future__ import annotations

from pathlib import Path

import rumc._core as core

ROOT = Path(__file__).resolve().parents[1]

EVALUATOR_MARKERS: dict[str, str] = {
    "True": 'node.kind == "True"',
    "False": 'node.kind == "False"',
    "Var": 'node.kind == "Var"',
    "Extern": '"Extern"',
    "Fun": '"Fun"',
    "App": 'node.kind == "App"',
    "If": 'node.kind in ("If", "Succ", "Iter")',
    "Numeral": '"Numeral"',
    "Zero": '"Zero"',
    "Succ": 'node.kind == "Succ"',
    "Iter": 'node.kind == "Iter"',
}

HYPOTHESIS_GENERATORS: dict[str, tuple[str, str]] = {
    "True": ("tests/test_frontend.py", "true"),
    "False": ("tests/test_frontend.py", "false"),
    "Var": ("tests/test_authors_oracle.py", "fun"),
    "Extern": ("tests/test_link_oracles.py", "extern"),
    "Fun": ("tests/test_authors_oracle.py", "fun"),
    "App": ("tests/test_frontend.py", "(fun f:Bool -> Bool. f)"),
    "If": ("tests/test_conditional_properties.py", "if"),
    "Numeral": ("tests/test_nat_author_differential.py", "st.integers"),
    "Zero": ("tests/test_nat_author_differential.py", "zero"),
    "Succ": ("tests/test_nat_author_differential.py", "succ"),
    "Iter": ("tests/test_nat_author_differential.py", "iter"),
}

LINEARITY_TESTS: dict[str, tuple[str, str]] = {
    "True": ("tests/test_frontend.py", "test_error_ranges"),
    "False": ("tests/test_frontend.py", "test_error_ranges"),
    "Var": ("tests/test_frontend.py", "test_tir_rejects_contraction_even_if_types_match"),
    "Extern": ("tests/test_extern_language.py", "test_multilinear_argument_reachability"),
    "Fun": ("tests/test_frontend.py", "test_tir_corruption"),
    "App": ("tests/test_frontend.py", "test_tir_rejects_contraction_even_if_types_match"),
    "If": ("tests/test_conditionals_frontend.py", "test_tir_rejects_bad_branch_use"),
    "Numeral": ("tests/test_naturals_frontend.py", "test_step_scope_and_annotation_checks"),
    "Zero": ("tests/test_naturals_frontend.py", "test_step_scope_and_annotation_checks"),
    "Succ": ("tests/test_naturals_frontend.py", "test_nat_diagnostics"),
    "Iter": ("tests/test_naturals_frontend.py", "test_step_scope_and_annotation_checks"),
}

LEAN_MODEL: dict[str, str] = {
    "True": "| truth",
    "False": "| falsity",
    "Var": "| var ",
    "Extern": "outside the Lean fragment: opaque neural holes are tested differentially, not modeled in Lean",
    "Fun": "| lam ",
    "App": "| app ",
    "If": "| cond ",
    "Numeral": "outside the Lean fragment: decimal numerals desugar to iterated succ over zero",
    "Zero": "| zero",
    "Succ": "| succ ",
    "Iter": "| iter ",
}

DOCS_MARKERS: dict[str, tuple[str, str]] = {
    "True": ("README.md", "`true`"),
    "False": ("README.md", "`false`"),
    "Var": ("README.md", "bound variable"),
    "Extern": ("docs/language.md", "`extern`"),
    "Fun": ("README.md", "`fun f:"),
    "App": ("README.md", "Application"),
    "If": ("README.md", "`if b then"),
    "Numeral": ("README.md", "`27`"),
    "Zero": ("README.md", "`zero`"),
    "Succ": ("README.md", "`succ 27`"),
    "Iter": ("README.md", "`iter n"),
}

Z3_ENTRIES: dict[str, str] = {
    "True": 'if k in ("true", "false"):',
    "False": 'if k in ("true", "false"):',
    "Var": 'if k == "var":',
    "Extern": 'if k == "extern":',
    "Fun": 'if k == "fun":',
    "App": 'if k == "app":',
    "If": 'if k == "if":',
    "Numeral": 'if k in ("zero", "numeral"):',
    "Zero": 'if k in ("zero", "numeral"):',
    "Succ": 'if k == "succ":',
    "Iter": 'if k == "iter":',
}


def test_every_tir_kind_is_registered() -> None:
    kinds = set(core.tir_kinds())
    assert kinds, "tir_kinds() returned empty list"

    assert set(EVALUATOR_MARKERS) == kinds
    eval_text = (ROOT / "python" / "rumc" / "evaluate.py").read_text(encoding="utf-8")
    for kind, marker in EVALUATOR_MARKERS.items():
        assert marker in eval_text, f"evaluator missing handler for {kind}"

    assert set(HYPOTHESIS_GENERATORS) == kinds
    for kind, (rel_path, marker) in HYPOTHESIS_GENERATORS.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert marker in text, f"generator {rel_path} missing marker for {kind}"

    assert set(LINEARITY_TESTS) == kinds
    for kind, (rel_path, func_name) in LINEARITY_TESTS.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert f"def {func_name}" in text, f"linearity test {func_name} missing in {rel_path} for {kind}"

    assert set(LEAN_MODEL) == kinds
    lean_text = (ROOT / "lean" / "Rum" / "Syntax.lean").read_text(encoding="utf-8")
    for kind, entry in LEAN_MODEL.items():
        if entry.startswith("outside the Lean fragment:"):
            assert len(entry) > len("outside the Lean fragment: "), f"empty reason for {kind}"
        else:
            assert entry in lean_text, f"Lean Syntax.lean missing {entry!r} for {kind}"

    assert set(DOCS_MARKERS) == kinds
    for kind, (rel_path, marker) in DOCS_MARKERS.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert marker in text, f"docs {rel_path} missing marker for {kind}"

    assert set(Z3_ENTRIES) == kinds
    z3_text = (ROOT / "tests" / "smt" / "rules.py").read_text(encoding="utf-8")
    for kind, marker in Z3_ENTRIES.items():
        assert marker in z3_text, f"Z3 rules.py missing marker for {kind}"
