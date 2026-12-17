"""Natural supports, exact powers, iteration gradients and tensor boundaries."""

from dataclasses import replace

import pytest
import rumc
import torch
from blake3 import blake3
from rumc.lir import canonical, dim

F64 = torch.float64
ADD = "def plus: Nat -> Nat -> Nat = fun a:Nat. fun b:Nat. iter a {zero=>b; succ y=>succ y}"
PARITY = "def parity: Nat -> Bool = fun n:Nat. iter n {zero=>true; succ y=>if y then false else true}"
COMMUTE = """def c: Bool -> Nat -> Nat = fun b:Bool. fun x:Nat.
(if b then (fun p:Nat. p) else (fun q:Nat. succ q)) (succ x)"""
STEP = "def t: Nat -> Bool -> Bool = fun n:Nat. fun x:Bool. iter n {zero=>x; succ y=>if y then false else true}"


def enc(n):
    return rumc.encode(rumc.VNat(n), rumc.NAT, device="cpu", dtype=F64)


def test_shift_full_support():
    mod = rumc.compile("def s: Nat->Nat = fun n:Nat. succ n", dtype=F64)
    for n in (0, 8, 9, 10, 11, 599, 600):
        assert torch.equal(mod(enc(n)), enc(n + 1))


def test_nat_full_decoder():
    for n in (0, 1, 9, 10, 11, 600):
        x = torch.nn.functional.pad(enc(n), (0, 3))
        assert rumc.decode(x, rumc.NAT) == rumc.VNat(n)
    for bad in (
        torch.zeros(10),
        torch.ones(2),
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([0.4, 0.6]),
    ):
        with pytest.raises(rumc.RumEvalError):
            rumc.decode(bad, rumc.NAT)
    with pytest.raises(rumc.RumEvalError):
        rumc.decode(torch.tensor([0.5, 0.5]), rumc.NAT, atol=0.5)
    with pytest.raises(rumc.RumShapeError):
        rumc.decode(torch.ones(1, 1), rumc.NAT)


def test_iteration_zero_term():
    model = rumc.compile(ADD, dtype=F64)
    assert torch.equal(model(enc(0), enc(8)), enc(8))
    assert torch.equal(model(enc(250), enc(300)), enc(550))
    mul = rumc.compile(
        "def m:Nat = iter 23 {zero=>zero; succ y=>iter 17 {zero=>y;succ z=>succ z}}",
        dtype=F64,
    )
    assert torch.equal(mul(), enc(391))


def test_shift_region_padding():
    m = rumc.compile(COMMUTE, dtype=F64)
    plan = m._layout.plan
    assert [op.tag for op in plan] == ["Input", "Input", "Shift", "IfRegion", "Output"]
    assert plan[3].args == (0, 2)
    assert sum(o.args.count(2) for o in plan) == 1
    assert all(
        len(b.params) == 1 and b.plan[0].tag == "Param" for b in plan[3].branches
    )
    b = torch.tensor([0.6, 0.4], dtype=F64, requires_grad=True)
    x = torch.tensor([0.1, 0.2, 0.7], dtype=F64, requires_grad=True)
    y = m(b, x)
    expected = b[0] * torch.nn.functional.pad(x, (1, 1)) + b[
        1
    ] * torch.nn.functional.pad(x, (2, 0))
    assert y.shape == (5,)
    torch.testing.assert_close(y, expected)
    assert torch.autograd.gradcheck(m, (b, x))
    assert torch.autograd.gradgradcheck(m, (b, x))


def test_iteration_state_gradients():
    m = rumc.compile(ADD, dtype=F64)
    n = torch.tensor([0.125, 0.25, 0.625], dtype=F64, requires_grad=True)
    x = torch.tensor([0.4, 0.6], dtype=F64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(m, (n, x))
    expected = torch.stack(
        [torch.nn.functional.pad(n, (i, 1 - i)) for i in range(2)], dim=1
    )
    torch.testing.assert_close(jac[1], expected)
    assert torch.autograd.gradcheck(m, (n, x))
    assert torch.autograd.gradgradcheck(m, (n, x))


@pytest.mark.parametrize("support", [1, 2, 5, 11])
@pytest.mark.parametrize("src", [ADD, STEP])
def test_expectation_signed_and_batched(src, support):
    mod = rumc.compile(src, dtype=F64)
    gen = torch.Generator().manual_seed(42)
    n = torch.randn(3, support, generator=gen, dtype=F64, requires_grad=True)
    x = torch.randn(3, 2, generator=gen, dtype=F64, requires_grad=True)
    expected = sum(
        n[:, k : k + 1]
        * (
            torch.nn.functional.pad(x, (k, support - 1 - k))
            if src == ADD
            else x.flip(-1)
            if k % 2
            else x
        )
        for k in range(support)
    )
    torch.testing.assert_close(mod(n, x), expected)
    assert torch.autograd.gradcheck(mod, (n[0], x[0]))
    assert torch.autograd.gradgradcheck(mod, (n[0], x[0]))


def test_natural_powers_and_folding():
    mod = rumc.compile(PARITY, dtype=F64)
    assert "powers=powers_" in mod.lir()
    assert torch.equal(
        mod(torch.eye(601, dtype=F64)), torch.eye(2, dtype=F64)[torch.arange(601) % 2]
    )
    q = rumc.compile(
        "def p:Bool = iter 500 {zero=>true;succ y=>if y then false else true}"
    )
    assert [op.tag for op in q._layout.plan] == ["ConstTensor", "Output"]
    assert torch.equal(q(), torch.tensor([1.0, 0.0]))
    # The dense power tensor is an optimization, not a condition for compiling.
    narrow = rumc.compile(PARITY, max_dense_elems=2, dtype=F64)
    assert "powers=" not in narrow.lir()
    for k in (0, 1, 2, 9, 11):
        assert torch.equal(narrow(enc(k)), mod(enc(k)))


def test_natural_limits_and_bad_iteration():
    for source in (
        "def t:Nat=4",
        "def t:Nat=succ 3",
        "def a:Nat=iter 2 {zero=>2;succ y=>succ y}",
    ):
        with pytest.raises(rumc.RumError, match="R0404"):
            rumc.compile(source, max_nat_support=4)
    m = rumc.compile(ADD, max_nat_support=4, dtype=F64)
    for n, x in (
        (enc(4), enc(0)),
        (enc(1), enc(3)),
        (torch.empty(0, dtype=F64), enc(2)),
    ):
        with pytest.raises(rumc.RumShapeError):
            m(n, x)
    for call in (
        m.to_dense,
        lambda: dim(rumc.Type("Fun", rumc.NAT, rumc.BOOL)),
        lambda: rumc.compile("def t:(Nat->Nat)->Nat = fun f:Nat->Nat. f zero"),
    ):
        with pytest.raises(rumc.RumError, match="R0403"):
            call()
    layout = m._layout
    a, b, loop, out = layout.plan
    body = loop.branches[0]
    for bad in (
        replace(loop, args=(0, 0)),
        replace(loop, branches=()),
        replace(loop, branches=(replace(body, params=()),)),
        replace(
            loop,
            branches=(
                replace(
                    body, plan=(replace(body.plan[0], tag="Input"), *body.plan[1:])
                ),
            ),
        ),
    ):
        edited = replace(layout, plan=(a, b, bad, out))
        with pytest.raises(rumc.RumError, match="IE0001"):
            rumc.verify_lir(replace(edited, hash=blake3(canonical(edited)).hexdigest()))


def test_closure_codec_and_scoped_columns():
    body = "fun x:Bool. iter n {zero=>x;succ y=>if y then false else true}"
    typed = rumc.check(f"def f:Nat->Bool->Bool=fun n:Nat. {body}")
    closure = rumc.evaluate(typed, [rumc.VNat(3)])
    matrix = rumc.encode(
        closure, rumc.Type("Fun", rumc.BOOL, rumc.BOOL), device="cpu", dtype=F64
    )
    assert torch.equal(matrix, torch.eye(2, dtype=F64).flip(0))
    caller = rumc.compile(
        f"def call: ((Bool->Bool)->Bool)->Nat->Bool = fun h:(Bool->Bool)->Bool. fun n:Nat. h ({body})",
        dtype=F64,
    )
    weight = torch.arange(8, dtype=F64).reshape(2, 4)
    counts = torch.eye(5, dtype=F64)
    result = caller(weight.expand(5, 2, 4), counts)
    expect = torch.stack(
        [weight @ (matrix if i % 2 else matrix.flip(0)).flatten() for i in range(5)]
    )
    assert torch.equal(result, expect)
    layout = caller._layout
    pos, fn = next((i, q) for i, q in enumerate(layout.plan) if q.tag == "LambdaRegion")
    region = fn.branches[0]
    changed = replace(fn, branches=(replace(region, params=region.params[::-1]),))
    edited = replace(
        layout, plan=(*layout.plan[:pos], changed, *layout.plan[pos + 1 :])
    )
    with pytest.raises(rumc.RumError, match="IE0001"):
        rumc.verify_lir(replace(edited, hash=blake3(canonical(edited)).hexdigest()))


def test_deep_iter_regions_are_stack_safe():
    depth = 1100
    src = (
        "def f:Nat="
        + "".join(
            "iter 1{zero=>" + (f"x{i - 1}" if i else "0") + f";succ x{i}=>"
            for i in range(depth)
        )
        + f"x{depth - 1}"
        + "}" * depth
    )
    assert rumc.decode(rumc.compile(src)(), rumc.NAT) == rumc.VNat(0)


def test_nat_cli(tmp_path, capsys):
    import json

    from rumc.__main__ import main

    source = tmp_path / "addition.rum"
    source.write_text(ADD, encoding="utf-8")
    assert main(["run", str(source), "11", "3"]) == 0
    assert json.loads(capsys.readouterr().out) == [0] * 14 + [1]


@pytest.mark.parametrize("src", [STEP, ADD, COMMUTE])
def test_nat_shape_specialized_fullgraph(src, request):
    request.addfinalizer(torch._dynamo.reset)
    mod = rumc.compile(src, dtype=F64)
    torch._dynamo.reset()
    traced = torch.compile(mod, fullgraph=True, backend="eager", dynamic=False)
    for size in (1, 3, 7):
        weights = torch.arange(1, size + 1, dtype=F64)
        fixed = torch.tensor([0.5, 0.25], dtype=F64)
        args = (fixed, weights) if src == COMMUTE else (weights, fixed)
        expected = mod(*args)
        torch.testing.assert_close(traced(*args), expected)
        exported = torch.export.export(mod, args).module()
        torch.testing.assert_close(exported(*args), expected)


def test_closed_inner_iteration_folds_without_erasing_dynamic_outer_state():
    sub = "(iter 3 {zero=>true;succ y=>if y then false else true})"
    source = f"def f:Bool->Bool=fun b:Bool. if b then {sub} else true"
    m = rumc.compile(source, dtype=F64)
    graph = m._layout.plan[1].branches[0]
    assert [op.tag for op in graph.plan] == ["ConstTensor"]
    assert graph.result == 0 and len(m._layout.buffers) == 1
    selector = torch.tensor([0.75, -0.25], dtype=F64)
    assert torch.equal(m(selector), selector.flip(0))
    source = f"def g:Nat->Bool=fun n:Nat. iter n {{zero=>true;succ x=>if x then {sub} else true}}"
    for dense in (2, 1 << 24):
        model = rumc.compile(source, max_dense_elems=dense, dtype=F64)
        assert model.lir().count("Unfold(") == 1
        assert model.lir().count("ConstTensor(") == 1
        assert torch.equal(
            model(torch.eye(7, dtype=F64)), torch.eye(2, dtype=F64)[torch.arange(7) % 2]
        )
    # The inner count is the outer state, not a compile-time constant.
    dynamic = rumc.compile("""def g:Nat=iter 3 {zero=>zero;succ a=>
    if (iter a {zero=>true;succ b=>if b then false else true}) then 1 else 2}""")
    assert dynamic.lir().count("Unfold(") == 2
    assert rumc.decode(dynamic(), rumc.NAT) == rumc.VNat(1)


def test_unknown_step_never_evaluated_as_a_closed_map():
    # No extern surface syntax here. Exercise the optimizer boundary with
    # a synthetic opaque call whose *linear* context looks closed.
    from rumc._nat import finish, with_powers
    from rumc._regions import RegionScope, _Budget, lower

    program = rumc.check(
        "def f:Bool=iter 3 {zero=>true;succ x=>if x then false else true}"
    )
    raw = lower(program, 1 << 24, 1 << 20)
    root = program.root
    count, base, body = root.children
    unknown = replace(
        body,
        kind="App",
        children=(replace(body, kind="Hole", children=(), ctx=()), body.children[0]),
    )
    n = replace(root, children=(count, base, unknown))
    scope = RegionScope(_Budget(root, 1 << 24, 1 << 20, frozenset()))
    op = replace(raw.plan[-2], buf="", cycle=-1)
    assert with_powers(op, n, scope) is op
    assert not scope.budget.buffers
    linked = replace(raw, holes=("opaque",))
    assert finish(linked, 4096, 1 << 24, 1 << 20) == linked


@pytest.mark.parametrize(
    "count",
    [
        "(if b then fun n:Nat.n else fun m:Nat.succ m) zero",
        "(fun h:Nat->Nat.h zero) (if b then fun n:Nat.n else fun m:Nat.succ m)",
        "((if b then fun n:Nat.fun q:Nat.iter n{zero=>q;succ i=>succ i} else fun m:Nat.fun r:Nat.succ (iter m{zero=>r;succ j=>succ j})) zero) zero",
    ],
)
def test_codec_applies_internal_nat_arrows(count):
    src = f"def p:Bool->Bool=fun b:Bool.iter ({count}) {{zero=>true;succ y=>if y then false else true}}"
    p = rumc.check(src)
    expected = torch.eye(2, dtype=F64)
    matrix = rumc.encode(rumc.evaluate(p), p.ty, device="cpu", dtype=F64)
    assert torch.equal(matrix, expected)
    assert torch.equal(rumc.compile(p, dtype=F64).to_dense(), expected)


def test_codec_applies_captured_nat_arrow():
    src = "def p:(Nat->Nat)->Bool->Bool=fun f:Nat->Nat.fun b:Bool.if b then (iter (f zero) {zero=>true;succ y=>if y then false else true}) else (iter (f 1) {zero=>true;succ z=>if z then false else true})"
    p = rumc.check(src)
    inc = rumc.evaluate(rumc.check("def inc:Nat->Nat=fun d:Nat.succ d"))
    finite = rumc.evaluate(p, [inc])
    ty = rumc.Type("Fun", rumc.BOOL, rumc.BOOL)
    assert torch.equal(
        rumc.encode(finite, ty, device="cpu", dtype=F64),
        torch.eye(2, dtype=F64).flip(0),
    )
    with pytest.raises(rumc.RumError, match="R0403"):
        rumc.encode(inc, inc.fn.ty, device="cpu", dtype=F64)


def test_codec_deep_successor_count_is_stack_safe():
    src = (
        "def f:Bool->Bool=fun x:Bool.iter ("
        + "succ " * 1100
        + "zero) {zero=>x;succ z=>z}"
    )
    p = rumc.check(src)
    matrix = rumc.encode(rumc.evaluate(p), p.ty, device="cpu", dtype=F64)
    assert torch.equal(matrix, torch.eye(2, dtype=F64))


def test_optional_powers_do_not_consume_required_budget():
    # Exact specialization of these nested body powers alone would require
    # more coordinate visits than the mandatory lowering actually needs.
    expensive = "def f:Nat->Bool=fun n:Nat.iter n{zero=>true;succ y=>iter 600{zero=>y;succ a=>iter 600{zero=>a;succ b=>if b then false else true}}}"
    low_work = rumc.compile(expensive, max_plan_ops=35)
    assert low_work.lir().count("Unfold(") == 3
    counts = torch.ones(1)
    assert torch.equal(low_work(counts), torch.tensor([1.0, 0.0]))
    default = rumc.compile(expensive)
    assert torch.equal(default(counts), torch.tensor([1.0, 0.0]))
    source = "def f:Nat->Bool->Bool=fun n:Nat.fun x:Bool.if (iter n {zero=>true;succ y=>if y then false else true}) then ((iter 2 {zero=>fun a:Bool.a;succ k=>k}) x) else x"
    n = torch.tensor([0.25, 0.5, 0.25])
    x = torch.tensor([0.25, -0.5])
    # This has a required 4-element closure and an optional 8-element table.
    for dense in range(4, 13):
        m = rumc.compile(source, max_dense_elems=dense)
        assert torch.equal(m(n, x), x)
        assert sum(buffer.numel() for buffer in m.buffers()) <= dense
    assert "powers=" in rumc.compile(source, max_dense_elems=12).lir()
    with pytest.raises(rumc.RumError, match="R0402"):
        rumc.compile(source, max_dense_elems=3)


@pytest.mark.parametrize(
    "source",
    [
        "def n:Nat=7",
        "def n:Nat=succ 6",
        "def n:Nat=iter 3{zero=>4;succ t=>succ t}",
    ],
)
def test_closed_nat_dense_conversion_checks_resolved_support(source, monkeypatch):
    for dense in (0, 2, 7):
        model = rumc.compile(source, max_dense_elems=dense, dtype=F64)
        assert torch.equal(model(), enc(7))  # Forward uses max_nat_support.

        def prohibit_materialization():
            pytest.fail("to_dense called forward before enforcing the dense limit")

        monkeypatch.setattr(model, "forward", prohibit_materialization)
        with pytest.raises(rumc.RumError, match="R0402.*8 elements"):
            model.to_dense()
    model = rumc.compile(source, max_dense_elems=8, dtype=F64)
    assert torch.equal(model.to_dense(), enc(7))


def test_cli_overbudget_nat_is_a_shape_error(tmp_path, capsys):
    from rumc.__main__ import main

    source = tmp_path / "add.rum"
    source.write_text(ADD, encoding="utf-8")
    for count in ("4096", "-1"):
        assert main(["run", str(source), count, "1"]) == 1
        assert "R0701" in capsys.readouterr().err
