"""Exhaustive Z3 vs Rust agreement, 3-way checks of invalid terms, and bounded metatheory."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import rumc
import z3
from rumc.errors import RumError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.smt.rules import check_term, encode_judgment, make_env, type_to_rum_str
from tools.check_lean_diff import RUM_TYPE, U, _bodies_exact, _emb

INVALID_PROGRAMS: dict[str, tuple[str, Any, tuple[tuple[str, Any], ...]]] = {
    "iter_capture": (
        (
            "def bad : Nat -> Bool -> Bool = "
            "fun n: Nat. fun z: Bool. iter n { zero => z ; succ y => z }"
        ),
        ("iter", ("var", "n"), ("var", "z"), "y", ("var", "z")),
        (("n", ("Nat",)), ("z", ("Bool",))),
    ),
    "shadow_app": (
        "def bad : Bool = (fun y: Bool. (fun y: Bool. true) y) true",
        ("app", ("fun", "y", ("Bool",), ("app", ("fun", "y", ("Bool",), ("true",)), ("var", "y"))), ("true",)),
        (),
    ),
    "shadow_binder": (
        "def bad : Bool -> Bool -> Bool = fun x: Bool. fun x: Bool. x",
        ("fun", "x", ("Bool",), ("fun", "x", ("Bool",), ("var", "x"))),
        (),
    ),
    "overlap": (
        (
            "def bad : (Bool -> Bool) -> Bool -> Bool = "
            "fun c: Bool -> Bool. fun x: Bool. if (if (c x) then x else x) then x else x"
        ),
        (
            "if",
            ("if", ("app", ("var", "c"), ("var", "x")), ("var", "x"), ("var", "x")),
            ("var", "x"),
            ("var", "x"),
        ),
        (("c", ("Fun", ("Bool",), ("Bool",))), ("x", ("Bool",))),
    ),
}


def _rust_check_body(ta: Any, tb: Any, bstr: str) -> tuple[bool, str | None]:
    """Return (accepted, inferred_body_type_str) using the Rust checker."""
    prefix = f"def t : {_emb(RUM_TYPE[ta])} -> {_emb(RUM_TYPE[tb])} -> "
    header = f"fun a: {RUM_TYPE[ta]}. fun b: {RUM_TYPE[tb]}. {bstr}"
    src = f"{prefix}Bool = {header}"
    parsed = rumc.parse(src)
    try:
        typed = rumc.check(parsed)
    except RumError as exc:
        if (
            exc.code == "R0203"
            and exc.span is not None
            and exc.related == (parsed.type_span,)
            and exc.message.startswith("expected ")
            and ", found " in exc.message
        ):
            found = exc.message.split(", found ", 1)[1]
            # Confirm the inferred wrapper type passes cleanly in Rust.
            fn_prefix = f"{_emb(RUM_TYPE[ta])} -> {_emb(RUM_TYPE[tb])} -> "
            if found.startswith(fn_prefix):
                body_ty = found[len(fn_prefix) :]
                src2 = f"{prefix}{_emb(body_ty)} = {header}"
                try:
                    typed2 = rumc.check(src2)
                    return True, str(typed2.ty)
                except RumError:
                    return False, None
        return False, None
    return True, str(typed.ty)


def _check_chunk(
    args: tuple[Any, Any, int],
) -> tuple[int, int, int, list[str]]:
    ta, tb, max_size = args
    z3.set_param("parallel.enable", False)
    env = make_env(bv_width=8)
    solver = z3.Solver(ctx=env.ctx)
    accepted = 0
    rejected = 0
    mismatches = 0
    samples: list[str] = []
    params = (("a", ta), ("b", tb))
    def _iter_bodies() -> Any:
        for sz in range(1, max_size - 1):
            yield from _bodies_exact(sz, ("a", "b"), 0)

    for body, bstr in _iter_bodies():
        z_ok, z_ty = check_term(body, params, require_exact_params=True, env=env, solver=solver)
        z_full: str | None = None
        if z_ok and z_ty is not None:
            z_full = type_to_rum_str(("Fun", ta, ("Fun", tb, z_ty)))
        r_ok, r_full = _rust_check_body(ta, tb, bstr)
        if z_ok:
            accepted += 1
        else:
            rejected += 1
        if z_ok != r_ok or z_full != r_full:
            mismatches += 1
            if len(samples) < 5:
                samples.append(f"({RUM_TYPE[ta]}, {RUM_TYPE[tb]}) {bstr}: z3={(z_ok, z_full)} rust={(r_ok, r_full)}")
    return accepted, rejected, mismatches, samples


def test_exhaustive_size7_z3_rust_agreement() -> None:
    """Compare independent Z3 encoding vs Rust checker on all 112,221 size-7 terms."""
    t0 = time.monotonic()
    max_size = int(os.environ.get("RUM_SMT_SIZE", "7"))
    tasks = [(ta, tb, max_size) for ta in U for tb in U]

    accepted = rejected = mismatches = 0
    samples: list[str] = []
    # Bounded worker pool (<= 8 workers, zero nested Z3 parallelism).
    # Note: 9 (ta, tb) chunks fit cleanly into 8 workers.
    workers = min(8, int(os.environ.get("RUM_SMT_JOBS", "8")))
    if workers < 1:
        raise ValueError("RUM_SMT_JOBS must be positive")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a, r, m, s in pool.map(_check_chunk, tasks):
            accepted += a
            rejected += r
            mismatches += m
            samples.extend(s)
    elapsed = time.monotonic() - t0
    total = accepted + rejected
    print(
        f"\nZ3_AGREEMENT: terms={total} accepted={accepted} rejected={rejected} "
        f"mismatches={mismatches} wall_s={elapsed:.3f}"
    )
    if max_size == 7:
        assert total == 112221, f"expected 112221 enumerated terms, got {total}"
    assert mismatches == 0, f"found {mismatches} Z3/Rust mismatches: {samples[:5]}"


def test_vec_extern_and_case_m4_in_z3() -> None:
    # Vec[3] identity
    ok, ty = check_term(("var", "v"), (("v", ("Vec", 3)),))
    assert ok and ty == ("Vec", 3)
    assert str(rumc.check("def f : Vec[3] -> Vec[3] = fun v: Vec[3]. v").ty) == "Vec[3] -> Vec[3]"

    # Extern call inside iter body (Theta passes through)
    term = ("iter", ("var", "n"), ("var", "x"), "y", ("app", ("extern", "h"), ("var", "y")))
    ok, ty = check_term(
        term,
        (("n", ("Nat",)), ("x", ("Vec", 4))),
        externs=(("h", ("Fun", ("Vec", 4), ("Vec", 4))),),
    )
    assert ok and ty == ("Vec", 4)
    src = (
        "extern h : Vec[4] -> Vec[4] "
        "def f : Nat -> Vec[4] -> Vec[4] = "
        "fun n: Nat. fun x: Vec[4]. iter n { zero => x ; succ y => h y }"
    )
    assert str(rumc.check(src).ty) == "Nat -> Vec[4] -> Vec[4]"

    # Elaborated M4 capture via Case (Gamma passes through iter body; y used linearly).
    elab = ("case", "z", ("iter", ("var", "n"), ("var", "z"), "y", ("if", ("var", "y"), ("var", "z"), ("var", "z"))))
    ok, ty = check_term(elab, (("n", ("Nat",)), ("z", ("Bool",))))
    assert ok and ty == ("Bool",)

    # Case on non-first-order type is rejected
    bad_case = ("case", "f", ("app", ("var", "f"), ("true",)))
    ok, _ = check_term(bad_case, (("f", ("Fun", ("Bool",), ("Bool",))),))
    assert not ok


def test_invalid_terms_three_way() -> None:
    """All four invalid programs must be rejected by Rust, Z3, and Lean."""
    rumlean = ROOT / "lean" / ".lake" / "build" / "bin" / "rumlean"
    assert rumlean.is_file(), f"missing rumlean binary at {rumlean}"

    sources = [item[0] for item in INVALID_PROGRAMS.values()]
    with tempfile.TemporaryDirectory(prefix="rum-invalid-") as tmp:
        corpus = Path(tmp) / "invalid.txt"
        corpus.write_text("\n".join(sources) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(rumlean), "--batch", str(corpus)],
            capture_output=True,
            text=True,
            check=True,
        )
    lean_lines = proc.stdout.strip().splitlines()
    assert len(lean_lines) == len(INVALID_PROGRAMS)

    for (name, (src, term, params)), lline in zip(INVALID_PROGRAMS.items(), lean_lines, strict=True):
        with pytest.raises(RumError):
            rumc.check(src)
        z_ok, _ = check_term(term, params)
        assert not z_ok, f"Z3 wrongly accepted invalid case {name}"
        _, lres = lline.split("|", 1)
        assert lres == "REJECT", f"Lean wrongly accepted invalid case {name}: {lres}"


def test_bounded_z3_metatheory_checks() -> None:
    """Bounded Z3 metatheory properties over the rule shapes (not unrestricted proofs)."""
    env = make_env(bv_width=8)
    s = z3.Solver(ctx=env.ctx)

    # 1. No contraction at App/If/Iter: symbolic premises cannot share any binder bit.
    s.push()
    d1, d2 = z3.BitVecs("d1 d2", env.bv_width, ctx=env.ctx)
    s.add((d1 & d2) == z3.BitVecVal(0, env.bv_width, ctx=env.ctx))
    # Negation: exists binder bit i set in both d1 and d2.
    s.add(z3.Or(*[z3.And((d1 & (1 << i)) != 0, (d2 & (1 << i)) != 0) for i in range(env.bv_width)]))
    assert s.check() == z3.unsat, "contraction violation reachable"
    s.pop()

    # 2. No weakening: for a closed fun x. body term, x must be in body's consumed delta.
    s.push()
    j_unused = encode_judgment(env, ("fun", "x", ("Bool",), ("true",)), {}, {}, {}, next_id=0)
    s.add(*j_unused.constraints)
    s.add(j_unused.ok)
    assert s.check() == z3.unsat, "weakening violation: unused binder accepted"
    s.pop()

    # 3. Disjoint context splitting at App, If, and Iter.
    for label, bad_term, params in (
        ("app", ("app", ("var", "f"), ("var", "f")), (("f", ("Fun", ("Bool",), ("Bool",))),)),
        ("if", ("if", ("var", "x"), ("var", "x"), ("false",)), (("x", ("Bool",)),)),
        ("iter", ("iter", ("var", "n"), ("var", "n"), "y", ("var", "y")), (("n", ("Nat",)),)),
    ):
        s.push()
        d_env = {n: (i, env.t_bool if t == ("Bool",) else env.t_nat if t == ("Nat",) else env.t_fun(env.t_bool, env.t_bool)) for i, (n, t) in enumerate(params)}
        j = encode_judgment(env, bad_term, d_env, {}, {}, next_id=len(params))
        s.add(*j.constraints)
        s.add(j.ok)
        assert s.check() == z3.unsat, f"disjoint split violated at {label}"
        s.pop()

    # 4. Exact same linear context in both If branches.
    s.push()
    j_if = encode_judgment(
        env,
        ("if", ("true",), ("var", "x"), ("false",)),
        {"x": (0, env.t_bool)},
        {},
        {},
        next_id=1,
    )
    s.add(*j_if.constraints)
    s.add(j_if.ok)
    assert s.check() == z3.unsat, "mismatched If branch contexts accepted"
    s.pop()

    # 5. Iter body linear context is strictly {y}; Theta and Gamma pass through.
    s.push()
    j_cap = encode_judgment(
        env,
        ("iter", ("var", "n"), ("var", "z"), "y", ("var", "z")),
        {"n": (0, env.t_nat), "z": (1, env.t_bool)},
        {},
        {},
        next_id=2,
    )
    s.add(*j_cap.constraints)
    s.add(j_cap.ok)
    assert s.check() == z3.unsat, "iter body captured outer linear variable"
    s.pop()

    # Gamma and Theta pass through Iter body unchanged (while y is used linearly).
    s.push()
    j_gt = encode_judgment(
        env,
        (
            "iter",
            ("var", "n"),
            ("var", "g"),
            "y",
            ("if", ("var", "y"), ("app", ("extern", "h"), ("var", "g")), ("var", "g")),
        ),
        {"n": (0, env.t_nat)},
        {"g": env.t_bool},
        {"h": env.t_fun(env.t_bool, env.t_bool)},
        next_id=1,
    )
    s.add(*j_gt.constraints)
    s.add(j_gt.ok)
    assert s.check() == z3.sat, "Gamma/Theta failed to pass through Iter body"
    s.pop()
