"""Independent truth tables, real-coordinate checks and malformed scoped graphs."""

from dataclasses import replace
from itertools import product

import pytest
import rumc
import torch
from blake3 import blake3
from rumc.lir import Op, canonical, dim

GUARD = """def guard : Bool -> Bool -> Bool =
  fun hazard: Bool. fun go: Bool.
    if hazard then (if go then false else false) else go"""
NOT = "def neg: Bool -> Bool = fun b:Bool. if b then false else true"
COMMUTE = """def c : Bool -> Bool -> Bool =
 fun b: Bool. fun x: Bool.
 (if b then (fun p: Bool. p) else (fun q: Bool. if q then false else true))
 (if x then false else true)"""
BETA = """def c : Bool -> Bool -> Bool =
 fun b: Bool. fun x: Bool.
 (fun y:Bool. if b then y else (if y then false else true))
 (if x then false else true)"""
F64 = torch.float64


def test_branch_order():
    model = rumc.compile(GUARD)
    for i, j in product(range(2), repeat=2):
        basis = torch.eye(2)
        expected = basis[0 if i == 1 and j == 0 else 1]
        assert torch.equal(model(basis[i], basis[j]), expected)


def test_soft_selector_precision():
    model = rumc.compile(NOT, dtype=F64)
    b = torch.tensor([1 - 2**-32, 2**-32], dtype=F64)
    assert torch.equal(model(b), b.flip(0))


def test_soft_selector_jacobian():
    model = rumc.compile(NOT, dtype=F64)
    b = torch.tensor([0.37, 0.63], dtype=F64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(model, b)
    assert torch.equal(jac, torch.eye(2, dtype=F64).flip(0))


def test_guard_table_and_mixture():
    model = rumc.compile(GUARD, dtype=F64)
    f = rumc.check(GUARD)
    for i, j in product(range(2), repeat=2):
        values = [(rumc.VTrue(), rumc.VFalse())[k] for k in (i, j)]
        discrete = rumc.evaluate(f, values)
        args = [rumc.encode(v, rumc.BOOL, device="cpu", dtype=F64) for v in values]
        assert torch.equal(
            model(*args), rumc.encode(discrete, rumc.BOOL, device="cpu", dtype=F64)
        )
    h = torch.tensor([0.123, 0.877], dtype=F64)
    x = torch.tensor([0.7, 0.3], dtype=F64)
    e = torch.eye(2, dtype=F64)
    expected = sum(
        h[i] * x[j] * model(e[i], e[j]) for i, j in product(range(2), repeat=2)
    )
    torch.testing.assert_close(model(h, x), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        model(h, x), torch.stack((h[1] * x[0], h[0] * x.sum() + h[1] * x[1]))
    )


@pytest.mark.parametrize("src", [COMMUTE, BETA])
def test_argument_crosses_region_only_once(src):
    t = rumc.check(src)
    m = rumc.compile(t, max_dense_elems=2, dtype=F64)
    plan = m._layout.plan
    assert [op.tag for op in plan] == [
        "Input",
        "Input",
        "IfRegion",
        "IfRegion",
        "Output",
    ]
    assert plan[3].args == (0, 2)
    assert sum(op.args.count(2) for op in plan) == 1
    assert all(g.plan[0].tag == "Param" for g in plan[3].branches)
    assert "yield" in m.lir()
    for i, j in product(range(2), repeat=2):
        e = torch.eye(2, dtype=F64)
        truth = [rumc.VTrue(), rumc.VFalse()]
        assert torch.equal(
            m(e[i], e[j]),
            rumc.encode(
                rumc.evaluate(t, [truth[i], truth[j]]),
                rumc.BOOL,
                device="cpu",
                dtype=F64,
            ),
        )
    b = torch.tensor([0.7, 0.3], dtype=F64, requires_grad=True)
    x = torch.tensor([-0.45, 1.1], dtype=F64, requires_grad=True)
    torch.testing.assert_close(m(b, x), b[0] * x.flip(0) + b[1] * x)
    db, dx = torch.autograd.functional.jacobian(m, (b, x))
    torch.testing.assert_close(db, torch.stack((x.flip(0), x), dim=1))
    torch.testing.assert_close(dx, torch.stack((b.flip(0), b)))
    assert torch.autograd.gradcheck(m, (b, x))
    assert torch.autograd.gradgradcheck(m, (b, x))


@pytest.mark.parametrize("src", [GUARD, NOT, COMMUTE, BETA])
def test_real_multilinearity_and_gradients(src):
    m = rumc.compile(src, dtype=F64)
    rng = torch.Generator().manual_seed(313)
    xs = [
        torch.randn(s.shape, dtype=F64, generator=rng, requires_grad=True)
        for s in m.signature.inputs
    ]
    for i, x in enumerate(xs):
        y = torch.randn(x.shape, dtype=F64, generator=rng)

        def f(z, i=i):
            return m(*xs[:i], z, *xs[i + 1 :])

        assert torch.count_nonzero(f(torch.zeros_like(x))) == 0
        torch.testing.assert_close(
            f(-1.5 * x + 0.75 * y), -1.5 * f(x) + 0.75 * f(y), rtol=1e-12, atol=1e-12
        )
    assert torch.autograd.gradcheck(m, tuple(xs))
    assert torch.autograd.gradgradcheck(m, tuple(xs))


def _recursive_size(ops):
    return len(ops) + sum(_recursive_size(g.plan) for op in ops for g in op.branches)


def test_nested_plan_budget_and_reproducible_regions():
    typed = rumc.check(GUARD)
    layout = rumc.make_layout(typed)
    n = _recursive_size(layout.plan)
    assert n == 9
    assert rumc.make_layout(typed, max_plan_ops=n).hash == layout.hash
    with pytest.raises(rumc.RumError, match="R0405"):
        rumc.make_layout(typed, max_plan_ops=n - 1)
    renamed = rumc.check(GUARD.replace("hazard", "danger").replace("go", "act"))
    assert canonical(layout) == canonical(rumc.make_layout(renamed))
    assert canonical(layout) != canonical(
        rumc.make_layout(rumc.check(GUARD.replace("then false", "then true")))
    )


def test_nested_commuting_plan_linear_growth():
    for depth in [2, 5, 10]:
        body = "x"
        for i in reversed(range(depth)):
            body = f"(if b{i} then (fun t{i}: Bool. t{i}) else (fun f{i}: Bool. if f{i} then false else true)) ({body})"
        source = (
            "def c: "
            + "Bool -> " * (depth + 1)
            + "Bool = "
            + "".join(f"fun b{i}: Bool. " for i in range(depth))
            + "fun x: Bool. "
            + body
        )
        layout = rumc.make_layout(
            rumc.check(source), max_dense_elems=2, max_plan_ops=16 * depth + 10
        )
        assert _recursive_size(layout.plan) <= 8 * depth + 2
        with pytest.raises(rumc.RumError, match="R0405"):
            rumc.make_layout(
                rumc.check(source), max_dense_elems=2, max_plan_ops=2 * depth
            )


def _must_reject(original, region):
    bad = replace(original, plan=(*original.plan[:2], region, original.plan[-1]))
    bad = replace(bad, hash=blake3(canonical(bad)).hexdigest())
    with pytest.raises(rumc.RumError, match="IE0001"):
        rumc.verify_lir(bad)


def test_lexical_region_verifier():
    layout = rumc.make_layout(rumc.check(GUARD))
    op = layout.plan[2]
    yes, no = op.branches
    param, nested = yes.plan
    for edited in [
        replace(yes, params=(replace(yes.params[0], ty=rumc.Type("Vec", size=2)),)),
        replace(yes, params=()),
        replace(yes, plan=(replace(param, tag="Input"), nested)),
        replace(yes, plan=(param, replace(nested, args=(1,)))),
        replace(yes, plan=(param, replace(nested, args=(0, 0)))),
        replace(yes, result=20),
        replace(yes, plan=(param, replace(nested, shape=(3,)))),
        replace(yes, plan=(param, replace(nested, ty=rumc.Type("Vec", size=2)))),
        replace(yes, plan=(param, Op("Output", (0,), (2,), ty=rumc.BOOL))),
    ]:
        _must_reject(layout, replace(op, branches=(edited, no)))
    _must_reject(layout, replace(op, args=(0, 0)))
    _must_reject(layout, replace(op, branches=(yes,)))
    _must_reject(layout, replace(op, args=(0, 3)))
    _must_reject(layout, replace(op, shape=(2, 1)))


@pytest.mark.parametrize("size", [0, 2, 3, 784])
def test_opaque_vectors(size):
    ty = rumc.Type("Vec", size=size)
    assert dim(ty) == size
    src = f"def v: Bool -> Vec[{size}] -> Vec[{size}] = fun b: Bool. fun x:Vec[{size}]. if b then x else x"
    m = rumc.compile(src, dtype=F64)
    x = torch.arange(size, dtype=F64)
    torch.testing.assert_close(m(torch.tensor([0.3, -0.5], dtype=F64), x), -0.2 * x)
    v = rumc.decode(x, ty)
    assert torch.equal(rumc.encode(v, ty, device="cpu", dtype=F64), x)


def test_higher_order_conditional_and_open_lambda():
    src = """def c: Bool -> ((Bool -> Bool) -> Bool) -> Bool =
        fun b: Bool. fun k:(Bool -> Bool) -> Bool.
        k (fun x:Bool. if b then x else (if x then false else true))"""
    m = rumc.compile(src, dtype=F64)
    b = torch.tensor([0.3, 0.7], dtype=F64)
    k = torch.arange(8, dtype=F64).reshape(2, 4)
    torch.testing.assert_close(m(b, k), k @ torch.stack((b[0], b[1], b[1], b[0])))
    m.load_state_dict(m.state_dict())
    t = rumc.check(src)
    torch.testing.assert_close(
        rumc.encode(rumc.evaluate(t), t.ty, device="cpu", dtype=F64).flatten(),
        m.to_dense().flatten(),
    )


@pytest.mark.parametrize("batch", [1, 3, 128])
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_cpu_guard_matrix(batch, dtype):
    _matrix("cpu", batch, dtype)


def _matrix(device, batch, dtype):
    model = rumc.compile(GUARD, device=device, dtype=dtype)
    h = torch.tensor([0.25, 0.75], device=device, dtype=dtype).expand(batch, 2)
    x = torch.tensor([0.5, 0.5], device=device, dtype=dtype).expand(batch, 2)
    expected = torch.tensor([0.375, 0.625], device=device, dtype=dtype).expand(batch, 2)
    out = model(h, x)
    assert out.dtype == dtype and out.device == h.device
    assert torch.equal(out, expected) and torch.equal(model(h[0], x[0]), expected[0])


def test_guard_graph_capture():
    m = rumc.compile(GUARD)
    args = (torch.tensor([[0.25, 0.75]]), torch.tensor([[0.5, 0.5]]))
    expected = m(*args)
    assert torch.equal(
        torch.compile(m, backend="eager", fullgraph=True)(*args), expected
    )
    assert torch.equal(torch.export.export(m, args).module()(*args), expected)


def test_vector_nested_in_function_input():
    src = "def t: ((Vec[3] -> Bool) -> Bool) -> (Vec[3] -> Bool) -> Bool = fun k: (Vec[3] -> Bool) -> Bool. k"
    m = rumc.compile(src)
    k = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert torch.equal(m(k, x), k @ x.flatten())


def test_deep_conditionals_end_to_end():
    depth = 1300
    src = "def deep: Bool = " + "if true then " * depth + "false" + " else true" * depth
    m = rumc.compile(src)
    assert torch.equal(m(), torch.tensor([0.0, 1.0]))
    assert m.lir().count("IfRegion(") == depth


def test_closed_beta_argument_shared():
    src = "if true then false else true"
    for i in range(8):
        src = f"(fun x{i}:Bool. if true then x{i} else x{i}) ({src})"
    m = rumc.compile("def e:Bool = " + src, max_plan_ops=200)
    assert torch.equal(m(), torch.tensor([0.0, 1.0]))


def test_identity_argument_is_factored_below_dense_limit():
    src = "def test: Bool -> ((Bool -> Bool) -> Bool) -> Bool = fun b:Bool. fun h:(Bool -> Bool)->Bool. if b then h (fun x:Bool. x) else h (fun y:Bool. y)"
    m = rumc.compile(src, max_dense_elems=2)
    b = torch.tensor([0.2, 0.6])
    h = torch.arange(8.0).reshape(2, 4)
    torch.testing.assert_close(m(b, h), b.sum() * (h[:, 0] + h[:, 3]))


def test_nonidentity_internal_closure_factors_at_low_dense_budget():
    source = """def t: Bool -> ((Bool -> Bool) -> Bool) -> Bool =
      fun b:Bool. fun h:(Bool -> Bool)->Bool.
      if b then h (fun x:Bool. if x then true else false)
      else h (fun y:Bool. if y then false else true)"""
    model = rumc.compile(source, max_dense_elems=2)
    b = torch.tensor([0.25, 0.75])
    x = torch.arange(8.0).reshape(2, 4)
    assert torch.equal(
        model(b, x), b[0] * (x[:, 0] + x[:, 3]) + b[1] * (x[:, 1] + x[:, 2])
    )
    assert "ContractFactors" in model.lir()


def test_deep_internal_closure_basis_evaluation():
    depth = 1100
    expr = "if true then " * depth + "x" + " else x" * depth
    src = (
        "def deep: ((Bool -> Bool) -> Bool) -> Bool = fun h: (Bool -> Bool) -> Bool. h (fun x:Bool. "
        + expr
        + ")"
    )
    x = torch.arange(8.0).reshape(2, 4)
    for limit in [2, 4]:
        model = rumc.compile(src, max_dense_elems=limit)
        assert torch.equal(model(x), x[:, 0] + x[:, 3])


def test_eta_expanded_function_preserves_factoring():
    src = """def t: Bool -> ((Bool -> Bool) -> Bool) -> (Bool -> Bool) -> Bool =
      fun b:Bool. fun h:(Bool -> Bool) -> Bool. fun g:Bool -> Bool.
      if b then h (fun x:Bool. g x) else h g"""
    model = rumc.compile(src, max_dense_elems=2)
    b = torch.tensor([0.25, 0.75])
    h = torch.arange(8.0).reshape(2, 4)
    g = torch.arange(4.0).reshape(2, 2)
    assert torch.equal(model(b, h, g), h @ g.flatten())


def test_open_capture_below_dense_budget_and_gradients():
    source = """def t: Bool -> ((Bool -> Bool) -> Bool) -> Bool -> Bool =
      fun b:Bool. fun h:(Bool -> Bool)->Bool. fun c:Bool.
      if b then h (fun x:Bool. if c then x else (if x then false else true))
      else h (fun y:Bool. if y then c else c)"""
    model = rumc.compile(source, max_dense_elems=2, dtype=torch.float64)
    assert "ContractFactors" in model.lir() and "ConstTensor" not in model.lir()
    b = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
    h = torch.arange(8.0, dtype=torch.float64).reshape(2, 4).requires_grad_()
    c = torch.tensor([0.1, 0.8], dtype=torch.float64, requires_grad=True)
    want = b[0] * (h @ c[[0, 1, 1, 0]]) + b[1] * (h @ c[[0, 0, 1, 1]])
    torch.testing.assert_close(model(b, h, c), want)
    assert torch.autograd.gradcheck(model, (b, h, c))
    assert torch.autograd.gradgradcheck(model, (b, h, c))
    assert torch.equal(
        torch.compile(model, backend="eager", fullgraph=True)(b, h, c), model(b, h, c)
    )


def test_fused_curried_application_avoids_function_intermediate():
    src = """def t: ((Bool -> Bool) -> Bool -> Bool -> Bool) -> Bool -> Bool -> Bool -> Bool =
      fun h:(Bool -> Bool) -> Bool -> Bool -> Bool.
      fun c:Bool. fun u:Bool. fun v:Bool.
      h (fun x:Bool. if c then x else (if x then false else true)) u v"""
    model = rumc.compile(src, max_dense_elems=2, dtype=torch.float64)
    assert "ContractFactors" in model.lir() and "ConstTensor" not in model.lir()
    h = torch.arange(32.0, dtype=torch.float64).reshape(8, 4).requires_grad_()
    c, u, v = [
        torch.tensor(row, dtype=torch.float64, requires_grad=True)
        for row in [[0.1, 0.8], [0.4, -0.7], [0.3, 0.5]]
    ]
    want = torch.einsum("ovui,i,u,v->o", h.reshape(2, 2, 2, 4), c[[0, 1, 1, 0]], u, v)
    torch.testing.assert_close(model(h, c, u, v), want)
    assert torch.autograd.gradcheck(model, (h, c, u, v))
    assert torch.autograd.gradgradcheck(model, (h, c, u, v))
    torch.testing.assert_close(
        torch.compile(model, backend="eager", fullgraph=True)(h, c, u, v), want
    )


def test_multiple_internal_closures_in_one_spine():
    source = """def t: ((Bool -> Bool) -> (Bool -> Bool) -> Bool) -> Bool =
      fun h:(Bool -> Bool) -> (Bool -> Bool) -> Bool.
      h (fun x:Bool. if x then true else false) (fun y:Bool. if y then false else true)"""
    for budget in (2, 4):
        m = rumc.compile(source, max_dense_elems=budget, dtype=F64)
        assert "ContractFactors" in m.lir()
        h = torch.arange(32.0, dtype=F64).reshape(8, 4).requires_grad_()
        expected = torch.einsum(
            "ovi,i,v->o",
            h.reshape(2, 4, 4),
            h.new_tensor([1, 0, 0, 1]),
            h.new_tensor([0, 1, 1, 0]),
        )
        assert torch.equal(m(h), expected)
        assert torch.autograd.gradcheck(m, (h,))
        assert torch.autograd.gradgradcheck(m, (h,))
        assert torch.equal(
            torch.compile(m, backend="eager", fullgraph=True)(h), expected
        )


def test_two_open_closures_use_distinct_captures():
    src = """def t: ((Bool -> Bool) -> (Bool -> Bool) -> Bool) -> Bool -> Bool -> Bool =
      fun h:(Bool -> Bool) -> (Bool -> Bool) -> Bool. fun c:Bool. fun d:Bool.
      h (fun x:Bool. if c then x else (if x then false else true))
        (fun y:Bool. if y then d else d)"""
    m = rumc.compile(src, max_dense_elems=2, dtype=F64)
    h = torch.arange(32.0, dtype=F64).reshape(8, 4).requires_grad_()
    c = torch.tensor([0.2, 0.8], dtype=F64, requires_grad=True)
    d = torch.tensor([0.7, 0.1], dtype=F64, requires_grad=True)
    gold = torch.einsum(
        "ovi,i,v->o", h.reshape(2, 4, 4), c[[0, 1, 1, 0]], d[[0, 0, 1, 1]]
    )
    torch.testing.assert_close(m(h, c, d), gold)
    assert torch.autograd.gradcheck(m, (h, c, d))
    with pytest.raises(rumc.RumError, match="R0405"):
        rumc.compile(src, max_dense_elems=2, max_plan_ops=40)
