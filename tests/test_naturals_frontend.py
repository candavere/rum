"""Natural number source grammar, independent TIR checks and evaluator regressions."""

from dataclasses import replace

import pytest
from rumc.errors import RumEvalError
from rumc.evaluate import VFalse, VNat, VTrue, evaluate
from rumc.frontend import (
    BOOL,
    NAT,
    Diagnostic,
    IrViolation,
    check,
    parse,
    pretty,
    verify_tir,
)
from rumc.normalize import normalize

PARITY = (
    "def p:Nat->Bool=fun n:Nat. iter n {zero=>false; succ b=>if b then false else true}"
)
PLUS = "def add:Nat->Nat->Nat=fun n:Nat.fun m:Nat. iter n {zero=>m; succ v=>succ v}"
NESTED = "def mul:Nat=iter 23 {zero=>zero; succ v=>iter 17 {zero=>v; succ y=>succ y}}"
SHARE = (
    "def f:Bool->Nat->Nat=fun c:Bool. fun n:Nat. "
    "(if c then fun a:Nat.a else fun b:Nat.succ b) (succ n)"
)


@pytest.mark.parametrize(
    "source",
    [
        PARITY,
        PLUS,
        NESTED,
        SHARE,
        "def a:Nat=iter (if true then 0005 else 10) {zero=>0;succ n=>succ succ n}",
        "def a:Nat=iter iter 2 {zero=>0;succ n=>succ n} {zero=>10;succ n=>succ n}",
        "def a:Nat=(fun v:Nat.v) succ succ zero",
        "def a:Nat=4294967295",
        "def a:Nat=" + "0" * 5000 + "27",
        "def a:Nat=iter 2{zero=>(fun y:Nat.y) 1;succ y=>succ y}",
        "def f:(Nat->Bool)->Bool=fun k:Nat->Bool.k 0",
    ],
)
def test_parse_nat_roundtrip(source):
    p = parse(source)
    assert parse(pretty(p)) == p
    assert parse(pretty(check(p))) == p
    verify_tir(normalize(check(p)))


@pytest.mark.parametrize(
    ("source", "code", "name"),
    [
        ("def f:Nat=iter true {zero=>0;succ y=>y}", "R0207", "true"),
        (
            "def f:Bool->Bool=fun b:Bool.iter 2{zero=>true;succ x=>if x then b else b}",
            "R0208",
            "b",
        ),
        ("def f:Nat->Nat=fun b:Nat.iter 0{zero=>1;succ y=>b}", "R0208", "b"),
        (
            "def f:Nat=iter 3{zero=>true;succ y=>if y then 1 else 2}",
            "R0209",
            "if y then 1 else 2",
        ),
        ("def f:Nat=iter 1 {zero=>0;succ y=>1}", "R0202", "y"),
        ("def f:Nat->Nat=fun n:Nat.iter n{zero=>n;succ y=>y}", "R0201", "n"),
        ("def f:Nat=iter 1{zero=>n;succ n=>n}", "R0101", "n"),
        ("def f:Nat=iter n{zero=>zero;succ n=>n}", "R0101", "n"),
        ("def f:Nat->Nat=fun n:Nat.iter n{zero=>zero;succ n=>n}", "R0102", "n"),
        ("def f:Nat=succ true", "R0203", "true"),
        ("def f:Nat=iter 3{zero=>zero;succ y=>succ y", "R0002", ""),
        ("def f:Nat=4294967296", "R0003", "4294967296"),
        ("def f:Nat=23x", "R0004", "23x"),
    ],
)
def test_nat_diagnostics(source, code, name):
    src = "# π\n" + source
    with pytest.raises(Diagnostic) as bad:
        check(src)
    assert bad.value.code == code
    where = bad.value.span
    assert src.encode()[where.start : where.end].decode() == name
    if code == "R0208":
        assert name in str(bad.value)


def test_eval_unbounded_support():
    p = check(PARITY)
    fn = evaluate(p)
    nf = evaluate(normalize(p))
    for n in range(601):
        expected = VTrue() if n % 2 else VFalse()
        assert fn(VNat(n)) == nf(VNat(n)) == expected
    assert evaluate(check(PLUS), [VNat(250), VNat(300)]) == VNat(550)
    assert evaluate(check(NESTED)) == evaluate(normalize(check(NESTED))) == VNat(391)
    assert evaluate(check("def literal:Nat=4294967295")) == VNat(4294967295)


def test_deep_successors_and_iterators():
    for expression in [
        "succ " * 1300 + "zero",
        "iter 1 {zero=>" * 1300 + "0" + ";succ y=>succ y}" * 1300,
    ]:
        p = check(f"def n:Nat={expression}")
        assert evaluate(p) == evaluate(normalize(p)) == VNat(1300)
        assert evaluate(check(pretty(p))) == VNat(1300)


def test_shared_nat_argument():
    p = check(SHARE)
    nf = normalize(p)
    body = nf.root.children[0].children[0]
    assert body.kind == "If"
    _, yes, no = body.children
    assert yes.kind == "Succ" and yes is no.children[0] and yes.id in nf.shared
    for bit, expected in [(VTrue(), VNat(9)), (VFalse(), VNat(10))]:
        assert evaluate(p, [bit, VNat(8)]) == evaluate(nf, [bit, VNat(8)]) == expected


def test_capture_free_iteration_under_beta():
    p = check(
        "def f:Nat=(fun x:Nat. iter x{zero=>2;succ z=>succ z}) (iter 3{zero=>0;succ z=>succ z})"
    )
    assert evaluate(p) == evaluate(normalize(p)) == VNat(5)


def test_step_scope_and_annotation_checks():
    p = check(PLUS)
    first = p.root
    second = first.children[0]
    it = second.children[0]
    count, base, step = it.children
    for bad in [
        replace(it, children=(count, base, base)),
        replace(it, children=(replace(count, ty=BOOL), base, step)),
        replace(it, children=(count, base, replace(step, ctx=()))),
        replace(it, children=(count, base, replace(step, ty=BOOL))),
        replace(it, binder=count.binder),
        replace(it, children=(count, base, replace(step, children=(base,)))),
    ]:
        root = replace(first, children=(replace(second, children=(bad,)),))
        with pytest.raises(IrViolation):
            verify_tir(replace(p, root=root))
    for name in ("", "-1", "+1", "3.4", "1" * 6000, "4294967296"):
        literal = check("def n:Nat=5")
        with pytest.raises(IrViolation):
            verify_tir(replace(literal, root=replace(literal.root, name=name)))
    assert it.ty == NAT


@pytest.mark.parametrize("value", [-1, True, 1.2])
def test_invalid_nat_value(value):
    with pytest.raises(RumEvalError):
        VNat(value)


def test_finite_closure_with_count_capture():
    import rumc
    import torch

    source = (
        "def f:((Bool->Bool)->Bool)->Nat->Bool="
        "fun k:(Bool->Bool)->Bool. fun n:Nat. "
        "k (fun x:Bool. iter n {zero=>x;succ y=>if y then false else true})"
    )
    program = check(source)
    k = evaluate(check("def use:(Bool->Bool)->Bool=fun v:Bool->Bool.v true"))
    select_true = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64
    )
    module = rumc.compile(program, dtype=torch.float64)
    regions = [op for op in module._layout.plan if op.tag == "LambdaRegion"]
    assert len(regions) == 1
    scope = regions[0].branches[0]
    assert [s.ty for s in scope.params] == [NAT, BOOL]
    for i in range(13):
        count = torch.eye(13, dtype=torch.float64)[i]
        expect = evaluate(program, [k, VNat(i)])
        assert rumc.decode(module(select_true, count), BOOL) == expect
    weights = torch.tensor(
        [0.1, -0.2, 0.5, 0.25, 0.4], dtype=torch.float64, requires_grad=True
    )
    select_true.requires_grad_()
    expected = torch.stack((weights[::2].sum(), weights[1::2].sum()))
    torch.testing.assert_close(module(select_true, weights), expected)
    assert torch.autograd.gradcheck(module, (select_true, weights))
    assert torch.autograd.gradgradcheck(module, (select_true, weights))
