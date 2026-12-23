"""Lean certificate replay wiring for covered strict hole-free core plans."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

import rumc

from ._certificate import Certificate, ProofCheck, WeakerTolerance, certificate_hash
from .errors import CertificateError, RumError
from .evaluate import VFalse, VNat, VTrue, evaluate
from .frontend import BOOL, NAT, Type, check
from .lir import Layout, canonical, make_layout

PlanTy = Literal["bool", "nat", "bool_to_bool"]
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MANIFEST = _REPO_ROOT / "lean" / "statements.sha256"
_DEFAULT_RUMLEAN = _REPO_ROOT / "lean" / ".lake" / "build" / "bin" / "rumlean"
_BOOL_TO_BOOL = Type("Fun", BOOL, BOOL)


def encode_nat_bytes(n: int) -> list[int]:
    if n < 0:
        raise ValueError("nat byte encoding requires a nonnegative integer")
    if n < 256:
        return [0, n]
    return [1, n % 256, *encode_nat_bytes(n // 256)]


def encode_rat_bytes(q: Fraction) -> list[int]:
    sign = 1 if q.numerator < 0 else 0
    return [sign, *encode_nat_bytes(abs(q.numerator)), *encode_nat_bytes(q.denominator)]


def encode_core_plan_bool(value: bool) -> bytes:
    return bytes([10, 1 if value else 0])


def encode_core_plan_nat(value: int) -> bytes:
    return bytes([11, *encode_nat_bytes(value)])


def encode_core_plan_const_map(
    matrix: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
) -> bytes:
    raw: list[int] = [19]
    for row in matrix:
        for entry in row:
            raw.extend(encode_rat_bytes(entry))
    return bytes(raw)


def format_rat(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}"


def parse_strict_rat(text: str) -> Fraction:
    parts = text.split("/")
    if len(parts) != 2:
        raise CertificateError(f"invalid rational format: {text!r}")
    num_s, den_s = parts
    if not num_s or not den_s:
        raise CertificateError(f"invalid rational format: {text!r}")
    try:
        num = int(num_s)
        den = int(den_s)
    except ValueError as exc:
        raise CertificateError(f"invalid rational format: {text!r}") from exc
    if den <= 0 or num < 0:
        raise CertificateError(f"rational must be nonnegative with positive denominator: {text!r}")
    q = Fraction(num, den)
    if f"{q.numerator}/{q.denominator}" != text:
        raise CertificateError(f"rational is not in reduced canonical form: {text!r}")
    return q


def pinned_manifest_sha256(manifest_path: Path | None = None) -> str:
    path = manifest_path or _DEFAULT_MANIFEST
    if not path.is_file():
        raise CertificateError(f"missing pinned statement manifest: {path}")
    tokens = path.read_text(encoding="utf-8").split()
    if not tokens:
        raise CertificateError(f"empty statement manifest: {path}")
    digest = tokens[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise CertificateError(f"invalid manifest digest: {digest!r}")
    return digest


def _encode_lp(data: bytes) -> bytes:
    return len(data).to_bytes(8, "little") + data


def encode_derivation(source: str, ty: PlanTy, plan_bytes: bytes) -> bytes:
    """Encode canonical derivation bytes tied to source, type tag, and plan."""
    tag = b"\x01"
    return tag + _encode_lp(source.encode("utf-8")) + _encode_lp(ty.encode("ascii")) + _encode_lp(plan_bytes)


def expected_core_plan_bound(
    ty: PlanTy,
    *,
    eps: Fraction,
    enc_bound: Fraction = Fraction(0),
    ex: Fraction = Fraction(0),
    mx: Fraction = Fraction(1),
    matrix: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None = None,
) -> Fraction:
    if eps < 0 or enc_bound < 0 or ex < 0 or mx < 0:
        raise ValueError("bounds must be nonnegative")
    if ty in ("bool", "nat"):
        return enc_bound + eps
    if matrix is None:
        raise ValueError("matrix is required for bool_to_bool bound computation")
    row0 = abs(matrix[0][0]) + abs(matrix[0][1])
    row1 = abs(matrix[1][0]) + abs(matrix[1][1])
    mn = max(row0, row1)
    rnd = 3 * eps + 2 * eps * (mx + ex) + mn * ex
    return enc_bound + rnd


def _classify_and_lower(source: str) -> tuple[Layout, PlanTy, bytes, Fraction]:
    try:
        prog = check(source)
    except RumError as exc:
        raise CertificateError("source does not type-check for Lean replay") from exc
    if prog.externs:
        raise CertificateError("programs with externs or holes are outside Lean replay")
    layout = make_layout(prog)
    if layout.holes:
        raise CertificateError("programs with externs or holes are outside Lean replay")
    val = evaluate(prog)
    if prog.ty == BOOL:
        if isinstance(val, VTrue):
            return layout, "bool", encode_core_plan_bool(True), Fraction(0)
        if isinstance(val, VFalse):
            return layout, "bool", encode_core_plan_bool(False), Fraction(0)
        raise CertificateError("unexpected Boolean evaluation result")
    if prog.ty == NAT:
        if isinstance(val, VNat):
            return layout, "nat", encode_core_plan_nat(val.n), Fraction(0)
        raise CertificateError("unexpected Nat evaluation result")
    if prog.ty == _BOOL_TO_BOOL:
        if not callable(val):
            raise CertificateError("unexpected function evaluation result")
        out_t = val(VTrue())
        out_f = val(VFalse())
        if isinstance(out_t, VTrue):
            col0 = (Fraction(1), Fraction(0))
        elif isinstance(out_t, VFalse):
            col0 = (Fraction(0), Fraction(1))
        else:
            raise CertificateError("unexpected Boolean output on true")
        if isinstance(out_f, VTrue):
            col1 = (Fraction(1), Fraction(0))
        elif isinstance(out_f, VFalse):
            col1 = (Fraction(0), Fraction(1))
        else:
            raise CertificateError("unexpected Boolean output on false")
        matrix = ((col0[0], col1[0]), (col0[1], col1[1]))
        plan = encode_core_plan_const_map(matrix)
        return layout, "bool_to_bool", plan, Fraction(0)
    raise CertificateError(f"type {prog.ty} is outside covered Lean replay types")


def _extract_const_map(
    source: str,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    prog = check(source)
    val = evaluate(prog)
    if not callable(val):
        raise CertificateError("expected callable Bool -> Bool program")
    out_t = val(VTrue())
    out_f = val(VFalse())
    col0 = (Fraction(1), Fraction(0)) if isinstance(out_t, VTrue) else (Fraction(0), Fraction(1))
    col1 = (Fraction(1), Fraction(0)) if isinstance(out_f, VTrue) else (Fraction(0), Fraction(1))
    return ((col0[0], col1[0]), (col0[1], col1[1]))


def verify_lean_certificate(
    cert: Certificate,
    *,
    plan_bytes: bytes,
    ty: PlanTy,
    eps: Fraction = Fraction(0),
    enc_bound: Fraction = Fraction(0),
    ex: Fraction = Fraction(0),
    mx: Fraction = Fraction(1),
    layout: Layout | None = None,
    manifest_path: Path | None = None,
    rumlean_bin: Path | None = None,
) -> Fraction:
    """Verify a Lean certificate by replaying plan bytes in `rumlean --replay`."""
    if cert.get("proof") != "lean":
        raise CertificateError("certificate proof level is not 'lean'")
    if cert.get("scope") != "paper_theorem" or cert.get("externs"):
        raise CertificateError("certificate scope is not a hole-free paper theorem")
    derivation = cert.get("derivation")
    if not isinstance(derivation, bytes) or not derivation:
        raise CertificateError("missing canonical derivation bytes")
    proof_check = cert.get("proof_check")
    if not isinstance(proof_check, dict):
        raise CertificateError("missing proof_check record")
    pc = cast(dict[str, Any], proof_check)
    if pc.get("proof") != "lean":
        raise CertificateError("proof_check.proof must be 'lean' for Lean replay evidence")
    stmt = pc.get("statement")
    if not isinstance(stmt, dict):
        raise CertificateError("missing proof_check.statement")
    stmt_d = cast(dict[str, Any], stmt)
    if stmt_d.get("name") != "plan_replay_sound":
        raise CertificateError("proof_check.statement.name must be 'plan_replay_sound'")
    expected_manifest = pinned_manifest_sha256(manifest_path)
    if stmt_d.get("manifest_sha256") != expected_manifest:
        raise CertificateError("proof_check.statement.manifest_sha256 mismatch")
    eps_field = pc.get("epsilon")
    if not isinstance(eps_field, str):
        raise CertificateError("proof_check.epsilon must be a rational string")
    expected_q = parse_strict_rat(eps_field)
    if layout is not None:
        expected_hash = certificate_hash(canonical(layout), derivation)
        if cert.get("hash") != expected_hash:
            raise CertificateError("certificate hash mismatch over LIR and derivation")
    binary = rumlean_bin or _DEFAULT_RUMLEAN
    if not binary.is_file():
        raise CertificateError(f"missing rumlean binary: {binary}")
    bytes_csv = ",".join(str(b) for b in plan_bytes)
    cmd = [
        str(binary),
        "--replay",
        ty,
        bytes_csv,
        format_rat(eps),
        format_rat(enc_bound),
        format_rat(expected_q),
        format_rat(ex),
        format_rat(mx),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    expected_line = f"ACCEPT|{ty}|{format_rat(expected_q)}|{len(plan_bytes)}"
    if proc.returncode != 0 or line != expected_line:
        raise CertificateError(f"Lean replay rejected plan: {line or proc.stderr.strip()}")
    return expected_q


def build_lean_certificate(
    source: str,
    *,
    eps: Fraction = Fraction(0),
    ex: Fraction = Fraction(0),
    mx: Fraction = Fraction(1),
    weaker_tolerance: WeakerTolerance | None = None,
    manifest_path: Path | None = None,
    rumlean_bin: Path | None = None,
) -> tuple[Certificate, PlanTy, bytes, Layout]:
    """Build and Lean-replay a certificate for a covered strict hole-free program."""
    layout, ty, plan_bytes, enc_bound = _classify_and_lower(source)
    matrix = _extract_const_map(source) if ty == "bool_to_bool" else None
    bound_q = expected_core_plan_bound(
        ty, eps=eps, enc_bound=enc_bound, ex=ex, mx=mx, matrix=matrix
    )
    derivation = encode_derivation(source, ty, plan_bytes)
    manifest = pinned_manifest_sha256(manifest_path)
    proof_check: ProofCheck = {
        "proof": "lean",
        "statement": {"name": "plan_replay_sound", "manifest_sha256": manifest},
        "epsilon": format_rat(bound_q),
    }
    cert: Certificate = {
        "status": "valid",
        "hash": certificate_hash(canonical(layout), derivation),
        "ir_version": layout.version,
        "rumc_version": rumc.__version__,
        "max_abs_deviation": 0.0,
        "externs": [],
        "scope": "paper_theorem",
        "proof": "lean",
        "derivation": derivation,
        "proof_check": proof_check,
    }
    if weaker_tolerance is not None:
        cert["weaker_tolerance"] = weaker_tolerance
    verify_lean_certificate(
        cert,
        plan_bytes=plan_bytes,
        ty=ty,
        eps=eps,
        enc_bound=enc_bound,
        ex=ex,
        mx=mx,
        layout=layout,
        manifest_path=manifest_path,
        rumlean_bin=rumlean_bin,
    )
    return cert, ty, plan_bytes, layout
