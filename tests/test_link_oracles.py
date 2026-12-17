"""Compare linked programs with source evaluation at fixed external maps."""

from dataclasses import replace

import pytest
import rumc
import torch
from blake3 import blake3
from hypothesis import given
from hypothesis import strategies as st
from oracle.profiles import DIFFERENTIAL
from rumc.lir import canonical

F64 = torch.float64
BLUR = """extern blur:Vec[2]->Vec[2]
def blur_n:Nat->Vec[2]->Vec[2]=fun n:Nat. fun img:Vec[2].
iter n {zero=>img;succ y=>blur y}"""
DIRECT = """extern h:Vec[2]->Vec[2]
def direct:Bool->Vec[2]->Vec[2]=fun b:Bool. fun x:Vec[2]. if b then x else h x"""
DECL = "extern h:Bool->Bool def f:Bool="


class Negate(torch.nn.Module):
    def forward(self, x):
        return x.flip(-1)


class Square(torch.nn.Module):
    def forward(self, x):
        return x.square()


def square(x):
    return rumc.VVec(tuple(a * a for a in x.data))


def test_deferred_opaque_calls():
    for expression, powered in (
        ("h true", False),
        ("iter 1 {zero=>true;succ x=>h x}", False),
        ("iter 3 {zero=>h true;succ x=>if x then false else true}", True),
    ):
        p = rumc.check(DECL + expression)
        plan = rumc.compile(p, dtype=F64)
        assert "Hole(" in plan.lir()
        assert ("powers=" in plan.lir()) == powered
        results = []
        for hole, reference in (
            (torch.nn.Identity(), lambda v: v),
            (
                Negate(),
                lambda v: rumc.VFalse() if isinstance(v, rumc.VTrue) else rumc.VTrue(),
            ),
        ):
            linked = rumc.link(plan, {"h": hole})
            expected = rumc.evaluate(p, holes={"h": reference})
            result = linked()
            assert result.dtype == F64
            assert torch.equal(
                result, rumc.encode(expected, rumc.BOOL, device="cpu", dtype=F64)
            )
            results.append(result)
        assert not torch.equal(*results)


def test_nonlinear_first_class_application():
    d = "extern h:Vec[2]->Vec[2] "
    x = torch.tensor([0.25, -0.5], dtype=F64)
    b = torch.tensor([0.3, 0.7], dtype=F64)
    for rhs in (
        "if b then h else (fun y:Vec[2].y)",
        "fun y:Vec[2].(if b then h else (fun z:Vec[2].z)) y",
    ):
        source = d + "def select:Bool->Vec[2]->Vec[2]=fun b:Bool." + rhs
        mod = rumc.link(source, {"h": Square()}, dtype=F64)
        torch.testing.assert_close(
            mod(b, x), b[0] * x.square() + b[1] * x, atol=1e-14, rtol=1e-12
        )
    bare = rumc.link(d + "def f:Vec[2]->Vec[2]=h", {"h": Square()}, dtype=F64)
    assert torch.equal(bare(x), x.square())


def test_resealed_hole_signature_is_checked():
    p = rumc.check(DECL + "h true")
    layout = rumc.make_layout(p)
    idx = next(i for i, o in enumerate(layout.plan) if o.tag == "Hole")
    for changes in (
        {"slot": True},
        {"slot": 1},
        {"args": ()},
        {"ty": rumc.NAT, "shape": (-1,)},
    ):
        plan = list(layout.plan)
        plan[idx] = replace(plan[idx], **changes)
        bad = replace(layout, plan=tuple(plan))
        with pytest.raises(rumc.RumError, match="hole"):
            rumc.verify_lir(replace(bad, hash=blake3(canonical(bad)).hexdigest()))
    other = rumc.make_layout(rumc.check(DECL.replace("h:", "other:") + "other true"))
    assert layout.hash != other.hash


def _linear_slots(p, model, shapes, expected, *, all_linear=False):
    indices = rumc.multilinear_slots(p)
    assert indices == expected
    rng = torch.Generator().manual_seed(641)
    sample = lambda width: torch.randn(3, width, dtype=F64, generator=rng)
    args = tuple(sample(s) for s in shapes)
    for i, width in enumerate(shapes):
        x = args[i]
        y = sample(width)
        a, b = sample(2)[0]

        def go(slot, i=i):
            return model(*args[:i], slot, *args[i + 1 :])

        actual = go(a * x + b * y)
        linear = a * go(x) + b * go(y)
        if i in indices or all_linear:
            torch.testing.assert_close(actual, linear, rtol=1e-12, atol=1e-12)
            assert torch.count_nonzero(go(torch.zeros_like(x))) == 0
        else:
            assert not torch.allclose(actual, linear, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("src,name,width", [(BLUR, "blur", 4), (DIRECT, "h", 2)])
def test_fixed_hole_linearity(src, name, width):
    p = rumc.check(src)
    for linear in (False, True):
        hole = torch.nn.Linear(2, 2, bias=False, dtype=F64) if linear else Square()
        if linear:
            with torch.no_grad():
                hole.weight.copy_(
                    torch.tensor([[0.125, 0.5], [-0.25, 0.75]], dtype=F64)
                )
        model = rumc.link(p, {name: hole}, dtype=F64).eval()
        _linear_slots(p, model, (width, 2), (0,), all_linear=linear)
        args = tuple(
            torch.linspace(0.1, 0.7, s, dtype=F64, requires_grad=True)
            for s in (width, 2)
        )
        assert torch.autograd.gradcheck(model, args)
        assert torch.autograd.gradgradcheck(model, args)


@st.composite
def linked_programs(draw):
    depth = draw(st.integers(1, 3))
    step = "z"
    for _ in range(depth):
        step = f"h ({step})"
    apply_first = draw(st.booleans())
    base = "h x" if apply_first else "x"
    body = f"iter n {{zero=>{base};succ z=>{step}}}"
    if draw(st.booleans()):
        body = f"(fun q:Vec[2]->Vec[2].q ({body})) (fun p:Vec[2].p)"
    source = (
        "extern h:Vec[2]->Vec[2] def f:Nat->Vec[2]->Vec[2]=fun n:Nat. fun x:Vec[2]. "
        + body
    )
    return source


REAL = st.floats(-0.9, 0.9, allow_infinity=False, allow_nan=False)


@given(linked_programs(), st.tuples(REAL, REAL), st.lists(REAL, min_size=1, max_size=5))
@DIFFERENTIAL
def test_hole_basis_and_soft_agreement(src, data, weights):
    p = rumc.check(src)
    module = rumc.link(p, {"h": Square()}, dtype=F64).eval()
    assert rumc.multilinear_slots(p) == (0,)
    x = torch.tensor(data, dtype=F64)
    counts = torch.tensor(weights, dtype=F64)
    basis = torch.eye(len(weights), dtype=F64)
    rows = []
    for n in range(len(weights)):
        value = rumc.evaluate(p, [rumc.VNat(n), rumc.VVec(data)], holes={"h": square})
        rows.append(torch.tensor(value.data, dtype=F64))
    expected = torch.stack(rows)
    torch.testing.assert_close(
        module(basis, x.expand(len(weights), 2)), expected, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        module(counts, x), counts @ expected, rtol=1e-12, atol=1e-12
    )


def test_determinism_probe_required():
    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("calls", torch.zeros(()))

        def forward(self, x):
            self.calls.add_(1)
            return x + self.calls

    code = None
    try:
        rumc.link(DIRECT, {"h": Counter()})
    except rumc.RumLinkError as error:
        code = error.code
    assert code == "R0704"


def test_bound_closure_columns_and_captured_extern():
    p = rumc.check("extern f:Bool->Bool def negate:Bool->Bool=f")
    no, yes = rumc.VFalse(), rumc.VTrue()
    neg = rumc.evaluate(p, holes={"f": lambda x: no if x == yes else yes})
    wrapped = rumc.evaluate(
        rumc.check("def call:(Bool->Bool)->Bool->Bool=fun f:Bool->Bool.fun x:Bool.f x"),
        [neg],
    )
    for closure in (neg, wrapped):
        result = rumc.encode(closure, p.ty, device="cpu", dtype=F64)
        assert torch.equal(result, torch.eye(2, dtype=F64).flip(0))
    vec = rumc.check(
        "extern h:Vec[2]->Vec[2] def apply:Vec[2]->Vec[2]=fun x:Vec[2].h x"
    )
    value = rumc.evaluate(
        vec, holes={"h": lambda x: rumc.VVec((x.data[1], 2 * x.data[0]))}
    )
    expected = torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=F64)
    assert torch.equal(rumc.encode(value, vec.ty, device="cpu", dtype=F64), expected)
