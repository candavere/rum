"""Strict conditional typing, reference semantics and sharing tests."""

import itertools
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from oracle.profiles import DIFFERENTIAL
from rumc import (
    Diagnostic,
    IrViolation,
    RumError,
    Type,
    check,
    evaluate,
    parse,
    pretty,
    verify_tir,
)
from rumc.evaluate import VFalse, VTrue, VVec
from rumc.normalize import normalize

GUARD = """def guard : Bool -> Bool -> Bool =
  fun hazard: Bool. fun go: Bool.
    if hazard then (if go then false else false) else go"""
M6 = "def m:Bool->Bool->Bool=fun c:Bool.fun x:Bool.if (if c then x else false) then x else x"
DISJOINT = (
    "def a:Bool->Bool->Bool->Bool=fun c:Bool.fun x:Bool.fun y:Bool.if c then x else y"
)


def _code(src):
    try:
        check(src)
    except RumError as problem:
        return problem.code
    return "accepted"


def test_merged_leftovers():
    assert _code(M6) == "R0205"


def test_disjoint_contexts():
    assert _code(DISJOINT) == "R0205"


def test_guard():
    p = check(GUARD)
    cond = p.root.children[0].children[0]
    assert cond.kind == "If" and cond.ctx == (0, 1)
    assert [c.ctx for c in cond.children] == [(0,), (1,), (1,)]
    assert parse(pretty(p)) == parse(GUARD)
    for pair in itertools.product((VTrue(), VFalse()), repeat=2):
        assert evaluate(p, pair) == (VFalse() if pair[0] == VTrue() else pair[1])


@pytest.mark.parametrize(
    "body,code",
    [
        ("if x then x else false", "R0201"),
        ("if x then false else x", "R0201"),
        ("if x then x else x", "R0201"),
        ("if (fun y:Bool.y) then x else x", "R0206"),
        ("if true then x else fun y:Bool.if y then x else x", "R0203"),
        ("if true then x else false", "R0205"),
        ("if x then false", "R0002"),
        ("if x then true else", "R0002"),
    ],
)
def test_if_diagnostics(body, code):
    src = "# π\n def a:Bool->Bool=fun x:Bool." + body
    with pytest.raises(Diagnostic) as exc:
        check(src)
    e = exc.value
    assert e.code == code and e.hint
    if code == "R0201":
        assert e.related[0].start < e.span.start
    if code == "R0205":
        assert "x" in e.message


def test_symmetric_difference_and_short_guard():
    with pytest.raises(Diagnostic, match="x, y"):
        check(DISJOINT)
    assert _code(GUARD.replace("(if go then false else false)", "false")) == "R0205"


@pytest.mark.parametrize("n", [0, 1, 16, 2**32 - 1])
def test_vec_is_opaque(n):
    p = check(f"def v:Vec[{n}]->Vec[{n}]=fun x:Vec[{n}]. if true then x else x")
    assert p.ty.result == Type("Vec", size=n)
    assert check(pretty(p)).ty == p.ty
    if n <= 16:
        v = VVec(tuple(float(i) for i in range(n)))
        assert evaluate(p, [v]) is v
    with pytest.raises(TypeError):
        evaluate(p, [VTrue()])


def test_vec_limits_and_types():
    assert _code("def x:Vec[4294967296]=true") == "R0003"
    assert _code("def x:Vec[12x]=true") == "R0004"
    assert _code("def x:Vec[]=true") == "R0001"
    assert _code("def x:Vec[2]->Vec[3]=fun x:Vec[2].x") == "R0203"
    assert _code("def x:Vec[2]->Bool=fun x:Vec[2].if x then true else false") == "R0206"
    p = check("def v: Vec[" + "0" * 5000 + "2] -> Vec[2] = fun x:Vec[2].x")
    assert p.ty.arg == Type("Vec", size=2)
    with pytest.raises(TypeError):
        evaluate(p, [VVec((1.0,))])
    for invalid in (-1, 2**32, True, None):
        with pytest.raises(ValueError):
            Type("Vec", size=invalid)


def test_tir_rejects_bad_branch_use():
    p = check(GUARD)
    hazard = p.root
    go = hazard.children[0]
    cond = go.children[0]
    pred, yes, no = cond.children
    for children in (
        (pred, yes, pred),
        (no, yes, no),
        (pred, yes, replace(no, id=yes.id)),
        (pred, yes, replace(no, ty=Type("Vec", size=2))),
    ):
        wrong = replace(cond, children=children)
        with pytest.raises(IrViolation):
            verify_tir(
                replace(
                    p, root=replace(hazard, children=(replace(go, children=(wrong,)),))
                )
            )


def test_beta_sharing_and_forged_alias():
    p = check(
        "def a:Bool = (fun x:Bool.if false then x else x) (if true then false else true)"
    )
    n = normalize(p)
    pred, yes, no = n.root.children
    assert yes is no and yes.kind == "If"
    assert evaluate(p) == evaluate(n) == VFalse()
    with pytest.raises(IrViolation):
        verify_tir(replace(n, root=replace(n.root, children=(pred, yes, replace(no)))))


def test_commutes_only_above_threshold():
    p = check(
        "def a:Bool=(if false then (fun x:Bool.x) else (fun y:Bool.if y then false else true)) true"
    )
    assert normalize(p, max_dense_elems=4).root.kind == "App"
    n = normalize(p, max_dense_elems=3)
    assert n.root.kind == "If"
    assert evaluate(p) == evaluate(n) == VFalse()


def test_variant_closures_get_distinct_binders():
    p = check(
        "def a:Bool->Bool->Bool=fun b:Bool.(fun f:Bool->Bool->Bool. if b then f true else f false) (fun x:Bool.fun y:Bool.if x then y else (if y then false else true))"
    )
    n = normalize(p)
    _, left, right = n.root.children[0].children
    assert left.binder != right.binder
    verify_tir(n)
    reparsed = check(pretty(n))
    for args in itertools.product((VTrue(), VFalse()), repeat=2):
        assert evaluate(p, args) == evaluate(n, args) == evaluate(reparsed, args)


def test_avoids_capture_with_same_spelling():
    p = check(
        "def a:Bool->Bool=(fun f:Bool->Bool. fun x:Bool.f x) (fun x:Bool.if x then false else true)"
    )
    assert evaluate(check(pretty(normalize(p))), [VFalse()]) == VTrue()


def test_deep_shared_graph_and_budget():
    v = "false"
    for _ in range(250):
        v = f"(if true then (fun x:Bool.x) else (fun y:Bool.y)) ({v})"
    p = check("def stress:Bool=" + v)
    n = normalize(p, max_dense_elems=2, max_plan_ops=3000)
    node = n.root
    for _ in range(250):
        assert node.kind == "If"
        assert node.children[1] is node.children[2]
        node = node.children[1]
    assert evaluate(n) == evaluate(p) == VFalse()
    with pytest.raises(RumError) as exc:
        normalize(p, max_dense_elems=2, max_plan_ops=15)
    assert exc.value.code == "R0405"
    assert "15" in exc.value.message and exc.value.span and exc.value.hint


@DIFFERENTIAL
@given(
    st.lists(
        st.tuples(st.booleans(), st.booleans(), st.booleans()), min_size=1, max_size=20
    )
)
def test_conditional_composition(levels):
    body = "x"
    expected = True
    for selector, a, b in levels:

        def branch(name, negate):
            term = f"if {name} then false else true" if negate else name
            return f"(fun {name}:Bool.{term})"

        body = f"(if {str(selector).lower()} then {branch('a', a)} else {branch('b', b)}) ({body})"
        expected ^= a if selector else b
    p = check("def a:Bool->Bool=fun x:Bool." + body)
    for bound in (2, 4):
        n = normalize(p, max_dense_elems=bound)
        verify_tir(n)
        assert p.ty == n.ty
        assert (
            evaluate(n, [VTrue()])
            == evaluate(p, [VTrue()])
            == (VTrue() if expected else VFalse())
        )


def test_nested_grammar():
    p = check("def nested:Bool=if if true then false else true then true else false")
    assert parse(pretty(p)) == parse(p.source)
    assert evaluate(p) == VFalse()
    assert _code("def a:Bool=(fun x:Bool.x) if true then true else false") == "R0001"
    deep = check(
        "def deep:Bool=" + "if true then " * 1300 + "true" + " else false" * 1300
    )
    assert evaluate(normalize(deep)) == VTrue()
    assert parse(pretty(deep)) == parse(deep.source)


def test_linear_figure_6a():
    # Check expected output ordering for this guard example.
    assert _code("def fig:Bool->Bool=fun x: Bool. if x then false else x") == "R0201"


def test_closed_shared_provenance_distinguishes_independent_occurrences():
    expr = "(if false then true else false)"
    independent = check(f"def v:Bool=if true then {expr} else {expr}")
    result = normalize(independent)
    assert not result.shared
    assert result.root.children[1] is not result.root.children[2]
    shared = check(f"def v:Bool=(fun x:Bool.if true then x else x) {expr}")
    result = normalize(shared)
    _, a, b = result.root.children
    assert a is b and a.id in result.shared


def test_every_rewrite_verifies_the_replacement(monkeypatch):
    import importlib

    norm = importlib.import_module("rumc.normalize")
    actual = norm.verify_tir_fragment
    judgements = []

    def observe(program, root, ty, ctx, bindings):
        judgements.append((root.kind, ty, ctx))
        return actual(program, root, ty, ctx, bindings)

    monkeypatch.setattr(norm, "verify_tir_fragment", observe)
    p = check(
        "def a:Bool->Bool=fun x:Bool.(if true then (fun z:Bool.z) else (fun y:Bool.y)) x"
    )
    normalize(p, max_dense_elems=3)
    assert [kind for kind, _, _ in judgements] == ["Var", "Var", "If"]
    assert all(ctx == (0,) for _, _, ctx in judgements)
