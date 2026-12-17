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
        ("def f:Nat=५", "R0004", "५"),
        ("def f:Nat=005٥", "R0004", "005٥"),
        ("def f:Nat=²", "R0004", "²"),
        ("def f:Nat=１２3", "R0004", "１２3"),
        ("def f:Vec[५]->Vec[1]=fun v:Vec[1].v", "R0004", "५"),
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
    padded = "0" * 5000 + "4294967295"
    assert evaluate(check(f"def literal:Nat={padded}")) == VNat(4294967295)
    assert parse("def literal:Nat=000") == parse("def literal:Nat=0")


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


# Applying the conditional first to the Nat still leaves a Bool argument.
# Lowering feeds that pending argument into each returned function.
CURRIED_SHARE = (
    "def p : Bool -> Nat -> Bool -> Bool = fun c:Bool. fun n:Nat. "
    "(if c then fun a:Nat. fun x:Bool. iter a {zero=>x;succ y=>y} "
    "else fun b:Nat. fun z:Bool. iter b {zero=>z;succ y=>if y then false else true}) "
    "(succ n)"
)


@pytest.mark.parametrize("support", [1, 3, 6])
def test_curried_conditional_uses_one_outer_shift(support):
    import rumc
    import torch

    typed = check(CURRIED_SHARE)
    dtype = torch.float64
    model = rumc.compile(typed, dtype=dtype)
    plan = model._layout.plan
    assert [op.tag for op in plan] == [
        "Input",
        "Input",
        "Input",
        "Shift",
        "IfRegion",
        "Output",
    ]
    assert plan[3].args == (1,)
    assert plan[4].args == (0, 3, 2)
    assert sum(op.args.count(3) for op in plan) == 1
    for branch in plan[4].branches:
        assert [op.tag for op in branch.plan] == ["Param", "Param", "Unfold"]
        assert [p.ty for p in branch.params] == [NAT, BOOL]
        assert branch.plan[2].args == (0, 1)

    basis = torch.eye(2, dtype=dtype)
    counts = torch.eye(support, dtype=dtype)
    values = (VTrue(), VFalse())
    for choice, value in enumerate(values):
        for coordinate, count in enumerate(counts):
            for bit, input_value in enumerate(values):
                result = model(basis[choice], count, basis[bit])
                assert rumc.decode(result, BOOL) == evaluate(
                    typed, (value, VNat(coordinate), input_value)
                )

    c = torch.tensor([0.4, -0.3], dtype=dtype, requires_grad=True)
    n = torch.linspace(-0.3, 0.6, support, dtype=dtype).requires_grad_()
    x = torch.tensor([0.25, -0.65], dtype=dtype, requires_grad=True)
    expected = c[0] * n.sum() * x + c[1] * (
        n[::2].sum() * x.flip(0) + n[1::2].sum() * x
    )
    torch.testing.assert_close(model(c, n, x), expected, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(model, (c, n, x))
    assert torch.autograd.gradgradcheck(model, (c, n, x))


@pytest.mark.parametrize(
    ("term", "code"),
    [
        ("5", "R0404"),
        ("succ 3", "R0404"),
        ("(iter 0 {zero=>fun n:Nat.n;succ h=>h}) zero", "R0403"),
        ("iter (if true then 0 else 3) {zero=>1;succ n=>succ n}", "R0404"),
        ("3", None),
    ],
)
@pytest.mark.parametrize("higher_order", [False, True])
def test_projected_nat_observes_eager_limits(term, code, higher_order):
    import rumc
    import torch

    body = f"fun x:Bool. iter (if true then zero else ({term})) {{zero=>x;succ y=>y}}"
    if higher_order:
        src = f"def p:((Bool->Bool)->Bool)->Bool=fun k:(Bool->Bool)->Bool.k ({body})"
        # Select the false input column of the supplied function.
        inputs = (torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),)
    else:
        src = f"def p:Bool->Bool={body}"
        inputs = (torch.tensor([0.0, 1.0]),)
    if code is None:
        assert torch.equal(
            rumc.compile(src, max_nat_support=4)(*inputs), torch.tensor([0.0, 1.0])
        )
    else:
        with pytest.raises(rumc.RumError) as exc:
            rumc.compile(src, max_nat_support=4)
        assert exc.value.code == code
