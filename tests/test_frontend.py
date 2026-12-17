"""Source, diagnostics, typing and evaluator regression checks."""

import subprocess
import sys
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rumc import (
    BOOL,
    Diagnostic,
    IrViolation,
    RumEvalError,
    Type,
    VClosure,
    VFalse,
    VTrue,
    check,
    evaluate,
    parse,
    pretty,
    verify_tir,
)

IDENTITY = "def identity : Bool -> Bool = fun x: Bool. x"
APPLY = (
    "def apply: (Bool -> Bool) -> Bool -> Bool = fun f:Bool -> Bool. fun x:Bool. f x"
)


def test_evaluator_is_torch_free():
    script = f"import sys, rumc; rumc.evaluate(rumc.check({IDENTITY!r})); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "source,code,marked",
    [
        ("def x : Bool = )", "R0001", ")"),
        ("def x : Bool = (true", "R0002", ""),
        ("def x : Bool = 4294967296", "R0003", "4294967296"),
        ("def x : Bool = 31abc", "R0004", "31abc"),
        ("def x : Bool = xyz", "R0101", "xyz"),
        ("def x : Bool -> Bool = fun y:Bool. (fun y:Bool. true) y", "R0102", "y"),
        ("def x : Bool -> Bool = fun y:Bool. y y", "R0201", "y"),
        ("def x : Bool -> Bool = fun y:Bool. true", "R0202", "y"),
        ("def x : Bool -> Bool = true", "R0203", "true"),
        ("def x : Bool = (fun y:Bool. y) (fun z:Bool. z)", "R0203", "(fun z:Bool. z)"),
        ("def x : Bool = true false", "R0204", "true"),
        (
            "def x : Bool -> Bool = fun x:Bool. (fun f:Bool->Bool. f x) (fun y:Bool. x y)",
            "R0204",
            "x",
        ),
        ("def x : Bool = (fun y:Bool. y) y", "R0101", "y"),
        ("def x : Bool = fun true:Bool. true", "R0001", "true"),
    ],
)
def test_error_ranges(source, code, marked):
    src = "# π\r\n" + source
    with pytest.raises(Diagnostic) as info:
        check(parse(src, filename="sample.rum"))
    problem = info.value
    assert problem.code == code and problem.hint
    site = problem.span
    assert site.filename == "sample.rum"
    assert src.encode()[site.start : site.end].decode() == marked
    if code in {"R0102", "R0201"}:
        (previous,) = problem.related
        assert previous.end <= site.start
        assert src.encode()[previous.start : previous.end].decode() == marked


def test_nested_lexical_capture():
    fn = evaluate(check(APPLY), [evaluate(check(IDENTITY))])
    assert isinstance(fn, VClosure)
    assert fn(VTrue()) == VTrue()
    assert fn(VFalse()) == VFalse()
    assert fn(VTrue()) == VTrue()
    with pytest.raises(TypeError):
        fn(fn)


def test_siblings_do_not_shadow_each_other():
    src = "def a: Bool = (fun x:Bool. x) ((fun x:Bool. x) true)"
    typed = check(src)
    assert typed.root.children[0].binder != typed.root.children[1].children[0].binder
    assert evaluate(typed) == VTrue()


def test_higher_order_identity_and_type_associativity():
    h = "(Bool -> Bool) -> Bool -> Bool"
    src = f"def h: ({h}) -> {h} = fun f: {h}. f"
    p = parse(src)
    assert p == parse(pretty(p))
    assert str(p.ty) == f"({h}) -> {h}"
    assert (
        evaluate(
            check(p), [evaluate(check(APPLY)), evaluate(check(IDENTITY)), VFalse()]
        )
        == VFalse()
    )


def test_tir_corruption():
    p = check(IDENTITY)
    (var,) = p.root.children
    for bad in (
        replace(var, id=p.root.id),
        replace(var, ctx=()),
        replace(var, binder=9),
        replace(var, name="unbound"),
        replace(var, ty=Type("Fun", BOOL, BOOL)),
        replace(var, kind="False"),
        replace(var, span=replace(var.span, start=-1)),
    ):
        broken = replace(p, root=replace(p.root, children=(bad,)))
        with pytest.raises(IrViolation):
            verify_tir(broken)
        with pytest.raises(RumEvalError, match="R0707"):
            evaluate(broken)


def test_tir_rejects_contraction_even_if_types_match():
    p = check(
        "def ex: (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = "
        "fun f:Bool -> Bool -> Bool. fun x:Bool. fun y:Bool. f x y"
    )
    (x_fn,) = p.root.children
    (y_fn,) = x_fn.children
    (app,) = y_fn.children
    left, right = app.children
    wrong = replace(right, binder=x_fn.binder, name=x_fn.name, ctx=(x_fn.binder,))
    y_fn = replace(y_fn, children=(replace(app, children=(left, wrong)),))
    x_fn = replace(x_fn, children=(y_fn,))
    with pytest.raises(IrViolation, match="split"):
        verify_tir(replace(p, root=replace(p.root, children=(x_fn,))))


def test_many_nested_groups_without_recursion():
    src = (
        "def x:"
        + "(" * 2500
        + "Bool"
        + ")" * 2500
        + "="
        + "(" * 2500
        + "false"
        + ")" * 2500
    )
    assert evaluate(check(src)) == VFalse()


def test_long_applications_without_recursion():
    src = "def x:Bool=" + "(fun x:Bool.x) (" * 1100 + "true" + ")" * 1100
    ast = parse(src)
    printed = parse(pretty(ast))
    try:
        equal = ast == printed
    except RecursionError as problem:
        raise AssertionError("AST comparison must handle deep terms") from problem
    assert equal
    assert evaluate(check(printed)) == VTrue()


@settings(max_examples=100, derandomize=True, deadline=None, database=None)
@given(st.booleans(), st.lists(st.booleans(), min_size=1, max_size=20))
def test_round_trip_and_composition(value, levels):
    term = "true" if value else "false"
    for higher in levels:
        prefix = (
            "(fun f:Bool -> Bool. f) (fun x:Bool.x)" if higher else "(fun x:Bool.x)"
        )
        term = f"({prefix}) # id\n ({term})"
    p = parse("def use:Bool=" + term)
    assert p == parse(pretty(p)) == parse(pretty(check(p)))
    assert evaluate(check(p)) == (VTrue() if value else VFalse())


@settings(max_examples=150, derandomize=True, deadline=None, database=None)
@given(st.text(max_size=256))
def test_invalid_strings_do_not_escape_diagnostics(text):
    try:
        p = parse("def example:Bool=" + text)
    except Diagnostic as err:
        assert err.code.startswith("R00") and err.hint
    else:
        assert p == parse(pretty(p))
