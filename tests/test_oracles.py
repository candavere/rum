"""Direct behavioral witnesses for linear typing and tensor correctness."""

import pytest
import rumc
import torch

ID = "def identity:Bool -> Bool = fun x:Bool. x"


def _code(src: str) -> str:
    try:
        rumc.check(src)
    except rumc.RumError as problem:
        return problem.code
    return "accepted"


def test_duplicate():
    assert _code("def dup:Bool->Bool=fun x:Bool. x x") == "R0201"


def test_overlap():
    source = "def f:(Bool -> Bool -> Bool) -> Bool -> Bool = fun k:Bool->Bool->Bool. fun x:Bool. k x x"
    assert _code(source) == "R0201"


def test_unused():
    assert _code("def unused:Bool->Bool=fun x:Bool. false") == "R0202"


def test_shadow():
    source = "def bad:Bool->Bool=fun y:Bool. (fun y:Bool. true) y"
    assert _code(source) == "R0102"


def test_basis_agreement():
    for bit in ("true", "false"):
        p = rumc.check(f"def k:Bool = {bit}")
        expected = rumc.encode(
            rumc.evaluate(p), rumc.BOOL, device="cpu", dtype=torch.float64
        )
        assert torch.equal(rumc.compile(p, dtype=torch.float64)(), expected)


def test_batch_agreement():
    p = rumc.check("def f:(Bool -> Bool) -> Bool = fun k:Bool->Bool. k true")
    identity = rumc.evaluate(rumc.check(ID))
    expected = rumc.encode(
        rumc.evaluate(p, [identity]), rumc.BOOL, device="cpu", dtype=torch.float64
    )
    tensor = torch.eye(2, dtype=torch.float64).expand(3, 2, 2)
    assert torch.equal(
        rumc.compile(p, dtype=torch.float64)(tensor), expected.expand(3, 2)
    )


def test_linearity_zero():
    model = rumc.compile(ID, dtype=torch.float64)
    a = torch.tensor([3.25, -8.125], dtype=torch.float64)
    b = torch.tensor([-3.0, 5.125], dtype=torch.float64)
    assert torch.equal(model(a + b), model(a) + model(b))
    assert torch.equal(model(a - a), torch.zeros_like(a))


def test_gradient_precision():
    model = rumc.compile(ID, dtype=torch.float64)
    point = torch.tensor([0.1, 0.9], dtype=torch.float64, requires_grad=True)
    assert model(point).dtype == torch.float64
    assert torch.autograd.gradcheck(model, (point,))
    assert torch.autograd.gradgradcheck(
        model,
        (point,),
        grad_outputs=(
            torch.tensor([0.8, -0.25], dtype=torch.float64, requires_grad=True),
        ),
    )


def test_invalid_evaluation_argument():
    with pytest.raises(TypeError):
        rumc.evaluate(rumc.check(ID), [True])
