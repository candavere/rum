"""Tests for end-to-end Lean certificate replay and exact bound enforcement."""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest
import rumc
import torch
from rumc._certificate import WeakerTolerance
from rumc._replay import (
    build_lean_certificate,
    encode_core_plan_const_map,
    encode_nat_bytes,
    pinned_manifest_sha256,
    verify_lean_certificate,
)
from rumc.errors import CertificateError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_covered_core_programs_pass_lean_replay() -> None:
    cases = [
        ((EXAMPLES / "closed.rum").read_text(), "bool", Fraction(0), Fraction(0)),
        ("def n : Nat = succ succ succ zero", "nat", Fraction(0), Fraction(0)),
        ((EXAMPLES / "identity.rum").read_text(), "bool_to_bool", Fraction(0), Fraction(0)),
        (
            (EXAMPLES / "closed.rum").read_text(),
            "bool",
            Fraction(1, 1000),
            Fraction(1, 1000),
        ),
        (
            (EXAMPLES / "identity.rum").read_text(),
            "bool_to_bool",
            Fraction(1, 1000),
            Fraction(5, 1000),
        ),
    ]
    manifest = pinned_manifest_sha256()
    for src, expected_ty, eps, expected_bound in cases:
        cert, ty, plan_bytes, layout = build_lean_certificate(src, eps=eps)
        assert ty == expected_ty
        assert cert["proof"] == "lean"
        assert cert["scope"] == "paper_theorem"
        assert cert["externs"] == []
        pc = cert["proof_check"]
        assert pc["proof"] == "lean"
        assert pc["statement"] == {"name": "plan_replay_sound", "manifest_sha256": manifest}
        assert pc["epsilon"] == f"{expected_bound.numerator}/{expected_bound.denominator}"
        verified = verify_lean_certificate(
            cert, plan_bytes=plan_bytes, ty=ty, eps=eps, layout=layout
        )
        assert verified == expected_bound


def test_bool_to_bool_admitted_input_bounds_are_enforced() -> None:
    src = (EXAMPLES / "identity.rum").read_text()
    eps = Fraction(1, 1000)
    ex = Fraction(1, 100)
    mx = Fraction(2, 1)
    # 3*eps + 2*eps*(mx + ex) + mn*ex with mn = 1
    expected = 3 * eps + 2 * eps * (mx + ex) + ex
    cert, ty, plan_bytes, layout = build_lean_certificate(src, eps=eps, ex=ex, mx=mx)
    assert cert["proof_check"]["epsilon"] == f"{expected.numerator}/{expected.denominator}"
    assert (
        verify_lean_certificate(
            cert, plan_bytes=plan_bytes, ty=ty, eps=eps, ex=ex, mx=mx, layout=layout
        )
        == expected
    )


def test_rejects_mismatched_or_weaker_epsilon_and_preserves_weaker_tolerance() -> None:
    src = (EXAMPLES / "identity.rum").read_text()
    eps = Fraction(1, 1000)
    wt: WeakerTolerance = {"epsilon": "1/10", "label": "relaxed-report"}
    cert, ty, plan_bytes, layout = build_lean_certificate(
        src, eps=eps, weaker_tolerance=wt
    )
    assert cert["weaker_tolerance"] == wt
    assert cert["proof_check"]["epsilon"] == "1/200"

    # Slightly looser epsilon must fail.
    looser = deepcopy(cert)
    looser["proof_check"]["epsilon"] = "501/100000"
    with pytest.raises(CertificateError):
        verify_lean_certificate(
            looser, plan_bytes=plan_bytes, ty=ty, eps=eps, layout=layout
        )

    # Substituting weaker_tolerance into proof_check.epsilon must fail.
    substituted = deepcopy(cert)
    substituted["proof_check"]["epsilon"] = wt["epsilon"]
    with pytest.raises(CertificateError):
        verify_lean_certificate(
            substituted, plan_bytes=plan_bytes, ty=ty, eps=eps, layout=layout
        )

    # Tighter epsilon than proved bound must also fail.
    tighter = deepcopy(cert)
    tighter["proof_check"]["epsilon"] = "4/1000"
    with pytest.raises(CertificateError):
        verify_lean_certificate(
            tighter, plan_bytes=plan_bytes, ty=ty, eps=eps, layout=layout
        )


def test_rejects_wrong_proof_level_statement_and_manifest() -> None:
    src = (EXAMPLES / "closed.rum").read_text()
    cert, ty, plan_bytes, layout = build_lean_certificate(src)

    for bad_level in ("paper_and_tests", "tests_only"):
        bad = deepcopy(cert)
        bad["proof_check"]["proof"] = bad_level  # type: ignore[typeddict-item]
        with pytest.raises(CertificateError):
            verify_lean_certificate(bad, plan_bytes=plan_bytes, ty=ty, layout=layout)

    bad_name = deepcopy(cert)
    bad_name["proof_check"]["statement"]["name"] = "compile_correct_a"
    with pytest.raises(CertificateError):
        verify_lean_certificate(bad_name, plan_bytes=plan_bytes, ty=ty, layout=layout)

    bad_manifest = deepcopy(cert)
    bad_manifest["proof_check"]["statement"]["manifest_sha256"] = "0" * 64
    with pytest.raises(CertificateError):
        verify_lean_certificate(bad_manifest, plan_bytes=plan_bytes, ty=ty, layout=layout)


def test_rejects_tampered_or_non_canonical_plan_bytes() -> None:
    src = (EXAMPLES / "identity.rum").read_text()
    cert, ty, plan_bytes, layout = build_lean_certificate(src)

    # Trailing garbage byte.
    with pytest.raises(CertificateError):
        verify_lean_certificate(
            cert, plan_bytes=plan_bytes + b"\x00", ty=ty, layout=layout
        )

    # Truncated plan bytes.
    with pytest.raises(CertificateError):
        verify_lean_certificate(cert, plan_bytes=plan_bytes[:-1], ty=ty, layout=layout)

    # Non-canonical rational encoding: 2/2 instead of 1/1 in constMap entry (0, 0).
    non_canon = bytes([
        19,
        0, *encode_nat_bytes(2), *encode_nat_bytes(2),
        0, *encode_nat_bytes(0), *encode_nat_bytes(1),
        0, *encode_nat_bytes(0), *encode_nat_bytes(1),
        0, *encode_nat_bytes(1), *encode_nat_bytes(1),
    ])
    with pytest.raises(CertificateError):
        verify_lean_certificate(cert, plan_bytes=non_canon, ty=ty, layout=layout)

    # Tampered constant matrix (flip entry (0, 0) from 1 to 2, changing bound).
    tampered = encode_core_plan_const_map(
        ((Fraction(2), Fraction(0)), (Fraction(0), Fraction(1)))
    )
    with pytest.raises(CertificateError):
        verify_lean_certificate(
            cert,
            plan_bytes=tampered,
            ty=ty,
            eps=Fraction(1, 1000),
            layout=layout,
        )


def test_uncovered_extern_rejected_and_ordinary_inference_unchanged() -> None:
    direct = (EXAMPLES / "direct.rum").read_text()
    with pytest.raises(CertificateError):
        build_lean_certificate(direct)

    identity = (EXAMPLES / "identity.rum").read_text()
    model = rumc.compile(identity)
    x = torch.tensor([0.25, 0.75], dtype=model.target.dtype)
    before = model(x).clone()
    cert, _, _, _ = build_lean_certificate(identity)
    assert cert["proof"] == "lean"
    after = model(x)
    assert torch.equal(before, after)
    # Ordinary default certify() remains paper_and_tests when replay is not invoked.
    assert model.certify()["proof"] == "paper_and_tests"
