#!/usr/bin/env python3
"""Lean versus Python differential check for the strict core fragment.

Generates the exhaustive size-7 corpus over two top-level binders (a, b) with
types in {Bool, Nat, Bool -> Bool} and fresh inner binders in scope inside
`fun` and `iter` step bodies, plus the golden corpus, four invalid programs,
and four Nat controls past 10. Compares `rumlean --batch` against `rumc`.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import rumc
import torch
from rumc.errors import RumError
from rumc.evaluate import Value, VClosure, VFalse, VNat, VTrue
from rumc.frontend import Type

OracleType: TypeAlias = (
    tuple[Literal["Bool", "Nat"]]
    | tuple[Literal["Fun"], "OracleType", "OracleType"]
)
Expr: TypeAlias = (
    tuple[Literal["true", "false", "zero"]]
    | tuple[Literal["var"], str]
    | tuple[Literal["succ"], "Expr"]
    | tuple[Literal["fun"], str, OracleType, "Expr"]
    | tuple[Literal["app"], "Expr", "Expr"]
    | tuple[Literal["if"], "Expr", "Expr", "Expr"]
    | tuple[Literal["iter"], "Expr", "Expr", str, "Expr"]
)

B: OracleType = ("Bool",)
N: OracleType = ("Nat",)
F_BB: OracleType = ("Fun", B, B)
U: tuple[OracleType, ...] = (B, N, F_BB)
RUM_TYPE: dict[OracleType, str] = {B: "Bool", N: "Nat", F_BB: "Bool -> Bool"}
FRESH_NAMES = ("c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "p")
GOLDEN = ("closed.rum", "identity.rum", "guard.rum", "apply.rum", "add.rum", "parity.rum")


class _TypeErr(Exception):
    pass


def _infer(e: Expr, delta: dict[str, OracleType]) -> tuple[OracleType, set[str]]:
    if e[0] in ("true", "false"):
        return B, set()
    if e[0] == "zero":
        return N, set()
    if e[0] == "succ":
        t, u = _infer(e[1], delta)
        if t != N:
            raise _TypeErr("succ of non-Nat")
        return N, u
    if e[0] == "var":
        x = e[1]
        if x in delta:
            return delta[x], {x}
        raise _TypeErr("unbound " + x)
    if e[0] == "fun":
        _, x, t1, body = e
        if x in delta:
            raise _TypeErr("shadowing " + x)
        t2, u = _infer(body, {**delta, x: t1})
        if x not in u:
            raise _TypeErr("unused " + x)
        return ("Fun", t1, t2), u - {x}
    if e[0] == "app":
        tf, u1 = _infer(e[1], delta)
        ta, u2 = _infer(e[2], delta)
        if tf[0] != "Fun" or tf[1] != ta:
            raise _TypeErr("invalid application")
        if u1 & u2:
            raise _TypeErr("used twice")
        return tf[2], u1 | u2
    if e[0] == "if":
        tc, u1 = _infer(e[1], delta)
        t2, u2 = _infer(e[2], delta)
        t3, u3 = _infer(e[3], delta)
        if tc != B or t2 != t3:
            raise _TypeErr("invalid conditional")
        if u1 & (u2 | u3) or u2 != u3:
            raise _TypeErr("conditional linearity")
        return t2, u1 | u2
    if e[0] == "iter":
        _, n, z, y, s = e
        tn, un = _infer(n, delta)
        tz, uz = _infer(z, delta)
        if tn != N or (un & uz) or y in delta:
            raise _TypeErr("invalid iteration")
        ts, us = _infer(s, {y: tz})
        if us != {y} or ts != tz:
            raise _TypeErr("iteration body")
        return tz, un | uz
    raise ValueError(e[0])


def _bodies_exact(
    size: int, vars_in_scope: tuple[str, ...], depth: int
) -> Iterator[tuple[Expr, str]]:
    if size <= 0:
        return
    if size == 1:
        leaves: tuple[tuple[Expr, str], ...] = (
            (("true",), "true"), (("false",), "false"), (("zero",), "zero")
        )
        for e, s in leaves:
            yield e, s
        for v in vars_in_scope:
            yield ("var", v), v
        return
    for e, s in _bodies_exact(size - 1, vars_in_scope, depth):
        yield ("succ", e), f"(succ {s})"
    for i in range(1, size - 1):
        j = size - 1 - i
        for f, fs in _bodies_exact(i, vars_in_scope, depth):
            for a, as_ in _bodies_exact(j, vars_in_scope, depth):
                yield ("app", f, a), f"({fs} {as_})"
    for p in range(1, size - 2):
        for left in range(1, size - 1 - p):
            r = size - 1 - p - left
            for cp, cps in _bodies_exact(p, vars_in_scope, depth):
                for cl, cls in _bodies_exact(left, vars_in_scope, depth):
                    for cr, crs in _bodies_exact(r, vars_in_scope, depth):
                        yield ("if", cp, cl, cr), f"(if {cps} then {cls} else {crs})"
    fresh = FRESH_NAMES[depth]
    inner_vars = (*vars_in_scope, fresh)
    for ty in U:
        for e, s in _bodies_exact(size - 1, inner_vars, depth + 1):
            yield ("fun", fresh, ty, e), f"(fun {fresh}: {RUM_TYPE[ty]}. {s})"
    for c in range(1, size - 2):
        for z in range(1, size - 1 - c):
            st = size - 1 - c - z
            for cc, ccs in _bodies_exact(c, vars_in_scope, depth):
                for cz, czs in _bodies_exact(z, vars_in_scope, depth):
                    for cs, css in _bodies_exact(st, inner_vars, depth + 1):
                        yield (
                            ("iter", cc, cz, fresh, cs),
                            f"(iter {ccs} {{ zero => {czs} ; succ {fresh} => {css} }})",
                        )


def _basis_values(ty: Type) -> list[Value]:
    if ty == rumc.BOOL:
        return [VTrue(), VFalse()]
    if ty == rumc.NAT:
        return [VNat(0), VNat(1), VNat(2), VNat(3)]
    if ty == Type("Fun", rumc.BOOL, rumc.BOOL):
        return [
            rumc.evaluate(rumc.check("def c : Bool -> Bool = fun x: Bool. if x then true else true")),
            rumc.evaluate(rumc.check("def c : Bool -> Bool = fun x: Bool. if x then false else false")),
            rumc.evaluate(rumc.check("def c : Bool -> Bool = fun x: Bool. x")),
            rumc.evaluate(rumc.check("def c : Bool -> Bool = fun x: Bool. if x then false else true")),
        ]
    return []


def _arg_types(ty: Type) -> tuple[list[Type], Type]:
    out: list[Type] = []
    while ty.arg is not None and ty.result is not None:
        out.append(ty.arg)
        ty = ty.result
    return out, ty


def _basis_assignments(types: list[Type]) -> list[tuple[Value, ...]]:
    out: list[tuple[Value, ...]] = [()]
    for ty in types:
        out = [(*a, v) for a in out for v in _basis_values(ty)]
    return out


def _val_str(v: Value) -> str:
    if isinstance(v, VTrue):
        return "VTrue()"
    if isinstance(v, VFalse):
        return "VFalse()"
    if isinstance(v, VNat):
        return f"VNat({v.n})"
    return "VClosure"


if TYPE_CHECKING:
    class _FlatFloatTensor(Protocol):
        def tolist(self) -> list[float]: ...


def _vec_str(v: Value, ty: Type) -> str:
    try:
        t = rumc.encode(v, ty, device="cpu", dtype=torch.float64)
        vals = [round(x) for x in cast("_FlatFloatTensor", t.flatten()).tolist()]
        return "[" + ",".join(str(x) for x in vals) + "]"
    except RumError:
        return "NA"


def _python_oracle(src: str) -> str:
    try:
        prog = rumc.check(src)
    except RumError:
        return "REJECT"
    args, res_ty = _arg_types(prog.ty)
    fn = rumc.evaluate(prog)
    checks: list[str] = []
    for assignment in _basis_assignments(args):
        try:
            v = fn
            for a in assignment:
                if not isinstance(v, VClosure):
                    raise TypeError("cannot apply a non-function value")
                v = v(a)
            checks.append(f"{_val_str(v)}:{_vec_str(v, res_ty)}")
        except (RumError, TypeError, ValueError, RuntimeError):
            checks.append("error:NA")
    return f"ACCEPT|{prog.ty}|" + ";".join(checks)


def _emb(s: str) -> str:
    return f"({s})" if " -> " in s else s


def _build_corpus() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for name in GOLDEN:
        src = " ".join((ROOT / "examples" / name).read_text(encoding="utf-8").split())
        cases.append((f"golden:{name}", src))

    all_bodies: list[tuple[Expr, str]] = []
    for s in range(1, 6):
        all_bodies.extend(_bodies_exact(s, ("a", "b"), 0))
    idx = 0
    for ta in U:
        for tb in U:
            for body, bstr in all_bodies:
                idx += 1
                try:
                    ty, uses = _infer(body, {"a": ta, "b": tb})
                    if uses != {"a", "b"}:
                        raise _TypeErr("unused visible binder")
                    tr = RUM_TYPE[ty]
                    expect = "accept"
                except _TypeErr:
                    tr = "Bool"
                    expect = "reject"
                src = (
                    f"def t{idx} : {_emb(RUM_TYPE[ta])} -> {_emb(RUM_TYPE[tb])} -> {tr} = "
                    f"fun a: {RUM_TYPE[ta]}. fun b: {RUM_TYPE[tb]}. {bstr}"
                )
                cases.append((f"enum:{idx}:{expect}", src))

    invalid = {
        "iter_capture": (
            "def bad : Nat -> Bool -> Bool = "
            "fun n: Nat. fun z: Bool. iter n { zero => z ; succ y => z }"
        ),
        "shadow_app": "def bad : Bool = (fun y: Bool. (fun y: Bool. true) y) true",
        "shadow_binder": "def bad : Bool -> Bool -> Bool = fun x: Bool. fun x: Bool. x",
        "overlap": (
            "def bad : (Bool -> Bool) -> Bool -> Bool = "
            "fun c: Bool -> Bool. fun x: Bool. if (if (c x) then x else x) then x else x"
        ),
    }
    for name, src in invalid.items():
        cases.append((f"invalid:{name}", src))

    for n in (11, 12, 15, 20):
        steps = "succ " * n + "zero"
        cases.append((f"nat:{n}", f"def nat{n} : Nat = {steps}"))
    return cases


def main() -> int:
    rumlean = ROOT / "lean" / ".lake" / "build" / "bin" / "rumlean"
    if not rumlean.is_file():
        print(f"check_lean_diff: missing rumlean binary at {rumlean}", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    cases = _build_corpus()
    with tempfile.TemporaryDirectory(prefix="rum-diff-") as tmp:
        corpus_path = Path(tmp) / "corpus.txt"
        corpus_path.write_text("\n".join(src for _, src in cases) + "\n", encoding="utf-8")
        tl0 = time.monotonic()
        proc = subprocess.run(
            [str(rumlean), "--batch", str(corpus_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        lean_wall = time.monotonic() - tl0

    lean_lines = proc.stdout.strip().split("\n")
    if len(lean_lines) != len(cases):
        print(
            f"check_lean_diff: line count mismatch lean={len(lean_lines)} expected={len(cases)}",
            file=sys.stderr,
        )
        return 1

    accepted = rejected = mismatches = 0
    for i, ((label, src), lline) in enumerate(zip(cases, lean_lines, strict=True)):
        i_str, lres = lline.split("|", 1)
        if int(i_str) != i:
            print(f"check_lean_diff: index mismatch got={i_str} expected={i}", file=sys.stderr)
            return 1
        pres = _python_oracle(src)
        if lres.startswith("ACCEPT"):
            accepted += 1
        else:
            rejected += 1
        if lres != pres:
            mismatches += 1
            if mismatches <= 10:
                print(f"MISMATCH {label}: lean={lres[:200]} python={pres[:200]}")

    total_wall = time.monotonic() - t0
    print(
        f"cases={len(cases)} accepted={accepted} rejected={rejected} "
        f"mismatches={mismatches} lean_wall_s={lean_wall:.3f} total_wall_s={total_wall:.3f}"
    )
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
