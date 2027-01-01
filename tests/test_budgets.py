"""Budget, overflow, and einsum fusion guard tests (P6, R0401-R0405)."""

from __future__ import annotations

import pytest
import rumc
import torch


def test_default_budget_constants():
    mod = rumc.compile("def id : Bool -> Bool = fun x: Bool. x")
    assert mod.max_dense_elems == 1 << 24
    assert mod.max_nat_support == 4096
    assert mod.max_plan_ops == 1 << 20


def test_r0401_names_type_and_product():
    ty = rumc.BOOL
    for _ in range(63):
        ty = rumc.Type("Fun", rumc.BOOL, ty)
    with pytest.raises(rumc.RumError) as exc:
        rumc.lir.dim(ty)
    err = exc.value
    assert err.code == "R0401"
    assert "Bool" in err.message
    assert str(1 << 64) in err.message
    assert err.hint


def test_r0402_compile_and_layout_diagnostics():
    src = "def wide : (Bool -> Bool -> Bool -> Bool -> Bool) -> Bool = fun f: Bool -> Bool -> Bool -> Bool -> Bool. f true true true true"
    prog = rumc.check(src)
    with pytest.raises(rumc.RumError) as exc:
        rumc.make_layout(prog, max_dense_elems=8)
    err = exc.value
    assert err.code == "R0402"
    assert "elements" in err.message
    assert "budget 8" in err.message
    assert "largest buffer" in err.message
    assert "type" in err.message
    assert err.hint

    with pytest.raises(rumc.RumError) as exc2:
        rumc.compile(src, max_dense_elems=8)
    assert exc2.value.code == "R0402"
    assert "largest buffer" in exc2.value.message
    assert "type" in exc2.value.message
    assert exc2.value.hint


def test_r0402_to_dense_diagnostic_and_no_materialization(monkeypatch):
    src = "def copy : Vec[4] -> Vec[4] = fun x: Vec[4]. x"
    mod = rumc.compile(src, max_dense_elems=8, dtype=torch.float64)

    def forbid(*_args, **_kwargs):
        raise AssertionError("to_dense called forward after budget exceeded")

    monkeypatch.setattr(mod, "forward", forbid)
    with pytest.raises(rumc.RumError) as exc:
        mod.to_dense()
    err = exc.value
    assert err.code == "R0402"
    assert "16 elements" in err.message
    assert "budget 8" in err.message
    assert "largest buffer" in err.message
    assert "type" in err.message
    assert "Vec[4]" in err.message
    assert err.hint


def test_einsum_fusion_label_limit():
    ty = " -> ".join(["Bool"] * 54)
    args = " ".join(["true"] * 53)
    src = f"def f : ({ty}) -> Bool = fun g: ({ty}). g {args}"
    with pytest.raises(rumc.RumError) as exc:
        rumc.compile(src)
    err = exc.value
    assert err.code == "R0402"
    assert "elements" in err.message
    assert "largest buffer" in err.message
    assert "type" in err.message
    assert err.hint


def test_nat_support_and_plan_ops_budgets():
    with pytest.raises(rumc.RumError) as exc:
        rumc.compile("def n : Nat = 10", max_nat_support=4)
    assert exc.value.code == "R0404"
    assert "4" in exc.value.message
    assert exc.value.hint

    with pytest.raises(rumc.RumError) as exc2:
        rumc.compile("def f : Bool -> Bool = fun x: Bool. x", max_plan_ops=1)
    assert exc2.value.code == "R0405"
    assert exc2.value.hint


def test_negative_budgets_rejected():
    for kw in (
        {"max_dense_elems": -1},
        {"max_nat_support": -1},
        {"max_plan_ops": -1},
    ):
        with pytest.raises(ValueError):
            rumc.compile("def yes : Bool = true", **kw)


def test_check_compile_names_breaking_hole(request):
    from rumc.diagnostics import check_compile

    request.addfinalizer(torch._dynamo.reset)
    torch._dynamo.reset()

    class BreakingHole(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch._dynamo.graph_break()
            return x

    src = """extern h : Vec[4] -> Vec[4]
def f : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then x else h x"""
    model = rumc.link(src, {"h": BreakingHole()}).eval()
    caught: rumc.RumLinkError | None = None
    try:
        check_compile(model)
    except rumc.RumLinkError as err:
        caught = err
    except Exception as err:
        raise AssertionError(f"expected RumLinkError naming hole h, got {type(err).__name__}: {err}") from err
    assert caught is not None
    assert caught.code == "R0704"
    assert "hole h" in caught.message


def test_direct_if_aliasing_and_autograd():
    class InplaceHole(torch.nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            inp.zero_()
            return inp + 1.0

    src = """extern h : Vec[4] -> Vec[4]
def f : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then x else h x"""
    model = rumc.link(src, {"h": InplaceHole()}).eval()
    assert model._direct_if is not None
    b = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    x_orig = x.clone()
    out = model(b, x)
    assert torch.equal(x, x_orig), "hole mutated caller input tensor"
    expected = b[:, 0:1] * x_orig + b[:, 1:2] * torch.ones_like(x_orig)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # Swapped branch and autograd check.
    src_swap = """extern h : Vec[4] -> Vec[4]
def g : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then h x else x"""
    hole = torch.nn.Linear(4, 4, bias=False)
    swapped = rumc.link(src_swap, {"h": hole}).eval()
    assert swapped._direct_if is not None and swapped._direct_if.swap
    b_grad = b.clone().requires_grad_(True)
    x_grad = x_orig.clone().requires_grad_(True)
    actual = swapped(b_grad, x_grad)
    actual.sum().backward()
    gb1, gx1, gw1 = b_grad.grad.clone(), x_grad.grad.clone(), hole.weight.grad.clone()

    b_ref = b.clone().requires_grad_(True)
    x_ref = x_orig.clone().requires_grad_(True)
    hole.zero_grad()
    ref = b_ref[:, 0:1] * hole(x_ref) + b_ref[:, 1:2] * x_ref
    ref.sum().backward()
    torch.testing.assert_close(actual.detach(), ref.detach())
    torch.testing.assert_close(gb1, b_ref.grad)
    torch.testing.assert_close(gx1, x_ref.grad)
    torch.testing.assert_close(gw1, hole.weight.grad)

    # Unbatched 1D input check.
    single = swapped(b[0], x_orig[0])
    torch.testing.assert_close(single, ref[0].detach())
