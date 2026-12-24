"""Independent Z3 encoding of the typing rules (Bool, Nat, Vec, Fun, Extern, Case).

Contexts are encoded as bit-vectors over binder indices (sets of consumed linear
binders) and types use a Z3 algebraic datatype matching the paper rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import z3


@dataclass(frozen=True)
class SmtEnv:
    """Reusable Z3 context and algebraic type datatype for one worker."""

    ctx: z3.Context
    ty_sort: z3.DatatypeSortRef
    t_bool: z3.ExprRef
    t_nat: z3.ExprRef
    t_vec: Any
    t_fun: Any
    bv_width: int


def make_env(bv_width: int = 8) -> SmtEnv:
    ctx = z3.Context()
    dt = z3.Datatype("RumType", ctx=ctx)
    dt.declare("TBool")
    dt.declare("TNat")
    dt.declare("TVec", ("size", z3.IntSort(ctx)))
    dt.declare("TFun", ("arg", dt), ("res", dt))
    ty_sort = dt.create()
    return SmtEnv(
        ctx=ctx,
        ty_sort=ty_sort,
        t_bool=ty_sort.TBool,
        t_nat=ty_sort.TNat,
        t_vec=ty_sort.TVec,
        t_fun=ty_sort.TFun,
        bv_width=bv_width,
    )


def _to_z3_type(env: SmtEnv, ty: Any) -> z3.ExprRef:
    if ty == ("Bool",):
        return env.t_bool
    if ty == ("Nat",):
        return env.t_nat
    if ty[0] == "Vec":
        return env.t_vec(z3.IntVal(ty[1], ctx=env.ctx))
    if ty[0] == "Fun":
        return env.t_fun(_to_z3_type(env, ty[1]), _to_z3_type(env, ty[2]))
    raise ValueError(f"unsupported type tuple: {ty!r}")


def _from_z3_type(env: SmtEnv, expr: z3.ExprRef) -> Any:
    if not z3.is_app(expr):
        raise ValueError(f"non-application Z3 type term: {expr!r}")
    name = expr.decl().name()
    if name == "TBool":
        return ("Bool",)
    if name == "TNat":
        return ("Nat",)
    if name == "TVec":
        return ("Vec", expr.arg(0).as_long())
    if name == "TFun":
        return ("Fun", _from_z3_type(env, expr.arg(0)), _from_z3_type(env, expr.arg(1)))
    raise ValueError(f"unknown Z3 type constructor: {name!r}")


def _bv_empty(env: SmtEnv) -> z3.BitVecRef:
    return z3.BitVecVal(0, env.bv_width, ctx=env.ctx)


def _bv_singleton(env: SmtEnv, bid: int) -> z3.BitVecRef:
    return z3.BitVecVal(1 << bid, env.bv_width, ctx=env.ctx)


def _first_order(env: SmtEnv, ty: z3.ExprRef) -> z3.BoolRef:
    return z3.Or(ty == env.t_bool, ty == env.t_nat, env.ty_sort.is_TVec(ty))


@dataclass
class EncodedJudgment:
    constraints: list[z3.BoolRef]
    ty: z3.ExprRef
    delta: z3.BitVecRef
    ok: z3.BoolRef


def encode_judgment(
    env: SmtEnv,
    term: Any,
    delta_env: dict[str, tuple[int, z3.ExprRef]],
    gamma_env: dict[str, z3.ExprRef],
    theta_env: dict[str, z3.ExprRef],
    next_id: int = 0,
    counter: list[int] | None = None,
) -> EncodedJudgment:
    """Encode Theta ; Gamma ; Delta |- term : ty as Z3 constraints.

    Rule coverage (explicitly matching the strict paper typing rules):
    - Var (linear or classical Gamma)
    - Extern (Theta)
    - True, False, Zero, Numeral
    - Succ
    - Fun (with strict shadowing check)
    - App (disjoint context split)
    - If (condition disjoint from branches, both branches share exact Delta)
    - Iter (linear body context is exactly {y}; Theta and Gamma pass through)
    - Case (first-order classical binding extension)
    """
    if counter is None:
        counter = [0]

    def fresh_ty() -> z3.ExprRef:
        idx = counter[0]
        counter[0] += 1
        return z3.Const(f"ty_{idx}", env.ty_sort)

    def fresh_bv() -> z3.BitVecRef:
        idx = counter[0]
        counter[0] += 1
        return z3.BitVec(f"d_{idx}", env.bv_width, ctx=env.ctx)

    def fresh_ok() -> z3.BoolRef:
        idx = counter[0]
        counter[0] += 1
        return z3.Bool(f"ok_{idx}", ctx=env.ctx)

    constraints: list[z3.BoolRef] = []

    def go(
        e: Any,
        d_env: dict[str, tuple[int, z3.ExprRef]],
        g_env: dict[str, z3.ExprRef],
        nid: int,
    ) -> tuple[z3.ExprRef, z3.BitVecRef, z3.BoolRef]:
        k = e[0]
        ty = fresh_ty()
        delta = fresh_bv()
        ok = fresh_ok()

        if k in ("true", "false"):
            constraints.append(ok == z3.BoolVal(True, ctx=env.ctx))
            constraints.append(ty == env.t_bool)
            constraints.append(delta == _bv_empty(env))
            return ty, delta, ok

        if k in ("zero", "numeral"):
            constraints.append(ok == z3.BoolVal(True, ctx=env.ctx))
            constraints.append(ty == env.t_nat)
            constraints.append(delta == _bv_empty(env))
            return ty, delta, ok

        if k == "var":
            x = e[1]
            if x in g_env:
                constraints.append(ok == z3.BoolVal(True, ctx=env.ctx))
                constraints.append(ty == g_env[x])
                constraints.append(delta == _bv_empty(env))
            elif x in d_env:
                bid, bty = d_env[x]
                constraints.append(ok == z3.BoolVal(True, ctx=env.ctx))
                constraints.append(ty == bty)
                constraints.append(delta == _bv_singleton(env, bid))
            else:
                constraints.append(ok == z3.BoolVal(False, ctx=env.ctx))
            return ty, delta, ok

        if k == "extern":
            f = e[1]
            if f in theta_env:
                constraints.append(ok == z3.BoolVal(True, ctx=env.ctx))
                constraints.append(ty == theta_env[f])
                constraints.append(delta == _bv_empty(env))
            else:
                constraints.append(ok == z3.BoolVal(False, ctx=env.ctx))
            return ty, delta, ok

        if k == "succ":
            t1, d1, ok1 = go(e[1], d_env, g_env, nid)
            constraints.append(ok == z3.And(ok1, t1 == env.t_nat))
            constraints.append(ty == env.t_nat)
            constraints.append(delta == d1)
            return ty, delta, ok

        if k == "fun":
            _, x, t1_spec, body = e
            if x in d_env or x in g_env or x in theta_env or nid >= env.bv_width:
                constraints.append(ok == z3.BoolVal(False, ctx=env.ctx))
                return ty, delta, ok
            t1 = _to_z3_type(env, t1_spec)
            x_bit = _bv_singleton(env, nid)
            t2, db, okb = go(body, {**d_env, x: (nid, t1)}, g_env, nid + 1)
            constraints.append(ok == z3.And(okb, (db & x_bit) == x_bit))
            constraints.append(ty == env.t_fun(t1, t2))
            constraints.append(delta == (db & ~x_bit))
            return ty, delta, ok

        if k == "app":
            tf, d1, ok1 = go(e[1], d_env, g_env, nid)
            ta, d2, ok2 = go(e[2], d_env, g_env, nid)
            tr = fresh_ty()
            constraints.append(
                ok == z3.And(ok1, ok2, tf == env.t_fun(ta, tr), (d1 & d2) == _bv_empty(env))
            )
            constraints.append(ty == tr)
            constraints.append(delta == (d1 | d2))
            return ty, delta, ok

        if k == "if":
            tc, d1, ok1 = go(e[1], d_env, g_env, nid)
            tl, d2, ok2 = go(e[2], d_env, g_env, nid)
            tr, d3, ok3 = go(e[3], d_env, g_env, nid)
            constraints.append(
                ok
                == z3.And(
                    ok1,
                    ok2,
                    ok3,
                    tc == env.t_bool,
                    tl == tr,
                    (d1 & d2) == _bv_empty(env),
                    d2 == d3,
                )
            )
            constraints.append(ty == tl)
            constraints.append(delta == (d1 | d2))
            return ty, delta, ok

        if k == "iter":
            _, count, base, y, step = e
            if y in d_env or y in g_env or y in theta_env or nid >= env.bv_width:
                constraints.append(ok == z3.BoolVal(False, ctx=env.ctx))
                return ty, delta, ok
            tn, d1, ok1 = go(count, d_env, g_env, nid)
            tz, d2, ok2 = go(base, d_env, g_env, nid)
            y_bit = _bv_singleton(env, nid)
            # Linear part of the step context is strictly {y}; Theta and Gamma pass through.
            ts, d3, ok3 = go(step, {y: (nid, tz)}, g_env, nid + 1)
            constraints.append(
                ok
                == z3.And(
                    ok1,
                    ok2,
                    ok3,
                    tn == env.t_nat,
                    (d1 & d2) == _bv_empty(env),
                    ts == tz,
                    d3 == y_bit,
                )
            )
            constraints.append(ty == tz)
            constraints.append(delta == (d1 | d2))
            return ty, delta, ok

        if k == "case":
            _, x, body = e
            if x not in d_env:
                constraints.append(ok == z3.BoolVal(False, ctx=env.ctx))
                return ty, delta, ok
            bid, bx_ty = d_env[x]
            x_bit = _bv_singleton(env, bid)
            rem = {name: val for name, val in d_env.items() if name != x}
            tb, db, okb = go(body, rem, {**g_env, x: bx_ty}, nid)
            constraints.append(ok == z3.And(okb, _first_order(env, bx_ty)))
            constraints.append(ty == tb)
            constraints.append(delta == (db | x_bit))
            return ty, delta, ok

        raise ValueError(f"unknown term kind: {k!r}")

    ty, delta, ok = go(term, delta_env, gamma_env, next_id)
    return EncodedJudgment(constraints=constraints, ty=ty, delta=delta, ok=ok)


def check_term(
    term: Any,
    param_types: tuple[tuple[str, Any], ...] = (),
    *,
    externs: tuple[tuple[str, Any], ...] = (),
    expected_ty: Any | None = None,
    require_exact_params: bool = True,
    env: SmtEnv | None = None,
    solver: z3.Solver | None = None,
) -> tuple[bool, Any | None]:
    """Check a term using Z3 and return (accepted, inferred_type_or_None)."""
    if env is None:
        env = make_env(bv_width=max(8, len(param_types) + 6))
    own_solver = solver is None
    if solver is None:
        solver = z3.Solver(ctx=env.ctx)

    if not own_solver:
        solver.push()
    try:
        theta_env = {name: _to_z3_type(env, ty) for name, ty in externs}
        delta_env: dict[str, tuple[int, z3.ExprRef]] = {}
        seen_names: set[str] = set(theta_env)
        for idx, (name, ty) in enumerate(param_types):
            if name in seen_names:
                return False, None
            seen_names.add(name)
            delta_env[name] = (idx, _to_z3_type(env, ty))
        judg = encode_judgment(env, term, delta_env, {}, theta_env, next_id=len(param_types))
        solver.add(*judg.constraints)
        solver.add(judg.ok)
        if require_exact_params:
            full_mask = (1 << len(param_types)) - 1
            solver.add(judg.delta == z3.BitVecVal(full_mask, env.bv_width, ctx=env.ctx))
        if expected_ty is not None:
            solver.add(judg.ty == _to_z3_type(env, expected_ty))
        if solver.check() != z3.sat:
            return False, None
        model = solver.model()
        inferred = _from_z3_type(env, model.eval(judg.ty, model_completion=True))
        return True, inferred
    finally:
        if not own_solver:
            solver.pop()


def type_to_rum_str(ty: Any) -> str:
    if ty == ("Bool",):
        return "Bool"
    if ty == ("Nat",):
        return "Nat"
    if ty[0] == "Vec":
        return f"Vec[{ty[1]}]"
    if ty[0] == "Fun":
        a = type_to_rum_str(ty[1])
        r = type_to_rum_str(ty[2])
        if ty[1][0] == "Fun":
            return f"({a}) -> {r}"
        return f"{a} -> {r}"
    raise ValueError(f"unknown type tuple: {ty!r}")
