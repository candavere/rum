"""Finite, linear tensor semantics and runtime contract tests."""

import os
from dataclasses import replace

import pytest
import rumc
import torch
from blake3 import blake3
from hypothesis import given, settings
from hypothesis import strategies as st
from rumc.lir import canonical, dim

IDENTITY = "def i : Bool -> Bool = fun x: Bool. x"
APPLY = "def a : (Bool -> Bool) -> Bool -> Bool = fun f: Bool -> Bool. fun x: Bool. f x"
TRACE = "def h : ((Bool -> Bool) -> Bool) -> Bool = fun g: (Bool -> Bool) -> Bool. g (fun x: Bool. x)"
COMPOSE = "def c: (Bool->Bool)->(Bool->Bool)->Bool->Bool = fun f:Bool->Bool. fun g:Bool->Bool. fun x:Bool. f (g x)"
SELECT = "def s:(Bool->Bool)->Bool = fun k:Bool->Bool. k false"
HIGH = "def high: ((Bool -> Bool) -> Bool) -> (Bool -> Bool) -> Bool = fun h:(Bool -> Bool) -> Bool. fun k: Bool -> Bool. h k"
OPEN = (IDENTITY, APPLY, TRACE, COMPOSE, SELECT, HIGH)
F64 = torch.float64


def test_dense_corpus():
    expected = torch.zeros(2, 2, 4)
    for i in range(2):
        for j in range(2):
            expected[i, j, 2 * i + j] = 1
    assert torch.equal(rumc.compile(APPLY).to_dense(), expected)
    assert torch.equal(rumc.compile(IDENTITY).to_dense(), torch.eye(2))
    module = rumc.compile(TRACE)
    w = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    assert torch.equal(module(w), w[:, 0] + w[:, 3])
    assert torch.equal(rumc.compile(HIGH)(w, torch.eye(2)), module(w))
    assert torch.equal(rumc.compile(SELECT)(torch.eye(2)), torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("src", OPEN)
def test_encoding(src):
    typed = rumc.check(src)
    f = rumc.evaluate(typed)
    matrix = rumc.encode(f, typed.ty, device="cpu", dtype=F64)
    dense = rumc.compile(src, dtype=F64).to_dense()
    assert torch.equal(dense.flatten(), matrix.flatten())
    value = rumc.decode(matrix, typed.ty)
    assert torch.equal(rumc.encode(value, typed.ty, device="cpu", dtype=F64), matrix)


def test_decode():
    assert rumc.decode(torch.tensor([1.0, 0.0]), rumc.BOOL) == rumc.VTrue()
    assert rumc.decode(torch.tensor([0.0, 1.0]), rumc.BOOL) == rumc.VFalse()
    for x in ([0.0, 0.0], [1.0, 1.0], [0.5, 0.5], [float("nan"), 0.0]):
        with pytest.raises(rumc.RumEvalError):
            rumc.decode(torch.tensor(x), rumc.BOOL)
    with pytest.raises(rumc.RumShapeError):
        rumc.decode(torch.zeros(3), rumc.BOOL)


@pytest.mark.parametrize("batch", [1, 3, 128])
def test_device_matrix(batch):
    device = "cpu"
    dtypes = [torch.float32, F64]
    for dtype in dtypes:
        mod = rumc.compile(APPLY, dtype=dtype, device=device)
        w = torch.tensor([[0, 1], [1, 0]], dtype=dtype, device=device).expand(
            batch, 2, 2
        )
        x = torch.arange(2 * batch, dtype=dtype, device=device).reshape(batch, 2)
        result = mod(w, x)
        assert result.dtype == dtype and result.device == x.device
        assert result.shape == (batch, 2) and torch.equal(result, x.flip(-1))


@pytest.mark.parametrize("src", OPEN)
def test_gradients(src):
    mod = rumc.compile(src, dtype=F64)
    rng = torch.Generator().manual_seed(73)
    args = tuple(
        torch.randn(s.shape, generator=rng, dtype=F64, requires_grad=True)
        for s in mod.signature.inputs
    )
    assert torch.autograd.gradcheck(mod, args)
    assert torch.autograd.gradgradcheck(mod, args)
    if src == IDENTITY:
        assert torch.equal(
            torch.autograd.functional.jacobian(mod, args)[0], torch.eye(2)
        )


@pytest.mark.parametrize("src", OPEN)
def test_multilinearity(src):
    mod = rumc.compile(src, dtype=F64)
    rng = torch.Generator().manual_seed(155)

    def sample(slot):
        return torch.randn(63, *slot.shape, generator=rng, dtype=F64)

    slots = mod.signature.inputs
    args = [sample(s) for s in slots]
    for i, slot in enumerate(slots):

        def apply(x, i=i):
            return mod(*args[:i], x, *args[i + 1 :])

        x, y = args[i], sample(slot)
        torch.testing.assert_close(
            apply(-1.5 * x + 2.75 * y),
            -1.5 * apply(x) + 2.75 * apply(y),
            atol=1e-12,
            rtol=1e-12,
        )
        assert not torch.count_nonzero(apply(torch.zeros_like(x)))


@settings(
    max_examples={"ci": 2000, "dev": 200, "nightly": 50000}[
        os.getenv("RUM_PROFILE", "dev")
    ],
    derandomize=os.getenv("RUM_PROFILE", "dev") != "nightly",
    deadline=None,
)
@given(st.lists(st.booleans(), min_size=0, max_size=12), st.booleans(), st.booleans())
def test_differential(wrappers, open_term, bit):
    # Typed Bool arguments either come from a binder or from a literal.
    # Each wrapper splits the context between a closed function and its argument.
    def wrap(x):
        for i, higher in enumerate(wrappers):
            if higher:
                x = f"(fun f{i}: Bool -> Bool. f{i} ({x})) (fun v{i}: Bool. v{i})"
            else:
                x = f"(fun v{i}: Bool. v{i}) ({x})"
        return x

    src = (
        "def a:Bool -> Bool = fun b: Bool. " + wrap("b")
        if open_term
        else "def a:Bool = " + wrap("true" if bit else "false")
    )
    typed = rumc.check(src)
    args = [rumc.VTrue() if bit else rumc.VFalse()] if open_term else []

    def encode(v):
        return rumc.encode(v, rumc.BOOL, device="cpu", dtype=F64)

    result = rumc.compile(typed, dtype=F64)(*(encode(v) for v in args))
    assert torch.equal(result, encode(rumc.evaluate(typed, args)))
    assert torch.equal(result, torch.tensor([float(bit), float(not bit)]))


def test_shape_dtype_and_device_failures():
    a = rumc.compile(APPLY)
    for args in [
        (),
        (torch.ones(2, 2), torch.ones(1, 2)),
        (torch.ones(3, 2, 2), torch.ones(2, 2)),
        (torch.ones(2), torch.ones(2)),
    ]:
        with pytest.raises(rumc.RumShapeError, match="R0701"):
            a(*args)
    with pytest.raises(rumc.RumDeviceError, match="R0702"):
        a(torch.eye(2), torch.ones(2, dtype=F64))
    for kwargs in ({"device": "meta"}, {"dtype": torch.float16}):
        with pytest.raises(rumc.RumDeviceError, match="R0702"):
            rumc.compile(IDENTITY, **kwargs)
    with pytest.raises(rumc.RumDeviceError):
        a.to(dtype=torch.bfloat16)
    assert a(torch.eye(2), torch.ones(2)).dtype == torch.float32
    assert a.double()(torch.eye(2, dtype=F64), torch.ones(2, dtype=F64)).dtype == F64


def test_constants():
    store = rumc.BufferStore()
    a, b = (rumc.compile("def yes: Bool = true", store=store) for _ in range(2))
    assert not list(a.parameters())
    assert a.literal is b.literal and not a.literal.requires_grad
    assert torch.equal(a(), torch.tensor([1.0, 0.0]))
    a().zero_()
    saved = a.state_dict()
    b.load_state_dict(saved)
    saved["literal"].zero_()
    with pytest.raises(rumc.CertificateError):
        a.load_state_dict(saved)
    assert torch.equal(b(), torch.tensor([1.0, 0.0]))


def test_hash_and_lir_validation():
    layout = rumc.make_layout(rumc.check(APPLY))
    assert (
        layout.hash
        == rumc.make_layout(rumc.check(APPLY.replace("fun x:", "fun   x:"))).hash
    )
    assert layout.hash == blake3(canonical(layout)).hexdigest()
    for changes in [{"args": (1, 4)}, {"shape": (4,)}, {"spec": "...ab,...b->...b"}]:
        new = replace(
            layout,
            plan=(*layout.plan[:2], replace(layout.plan[2], **changes), layout.plan[3]),
        )
        with pytest.raises(rumc.RumError, match="IE0001"):
            rumc.verify_lir(replace(new, hash=blake3(canonical(new)).hexdigest()))


def test_limits():
    model = rumc.compile(APPLY, max_dense_elems=4)
    assert torch.equal(model(torch.eye(2), torch.ones(2)), torch.ones(2))
    with pytest.raises(rumc.RumError, match="R0402"):
        model.to_dense()
    with pytest.raises(rumc.RumError, match="R0405"):
        rumc.compile(APPLY, max_plan_ops=2)
    ty = rumc.BOOL
    for _ in range(63):
        ty = rumc.Type("Fun", rumc.BOOL, ty)
    with pytest.raises(rumc.RumError, match="R0401"):
        dim(ty)


@pytest.mark.parametrize("src", [APPLY, TRACE, SELECT, "def yes: Bool = true"])
def test_graph_capture(src):
    mod = rumc.compile(src)
    args = tuple(torch.ones((3, *s.shape)) for s in mod.signature.inputs)
    ref = mod(*args)
    assert torch.equal(torch.compile(mod, backend="eager", fullgraph=True)(*args), ref)
    assert torch.equal(torch.export.export(mod, args).module()(*args), ref)


def test_unsupported_device_names_supported_set():
    for dev in ("meta", "mps", "xpu"):
        with pytest.raises(rumc.RumDeviceError) as exc:
            rumc.compile(IDENTITY, device=dev)
        err = exc.value
        assert err.code == "R0702"
        assert dev in err.message
        assert "(cpu, cuda)" in err.message
        assert err.hint

    mod = rumc.compile(IDENTITY)
    with pytest.raises(rumc.RumDeviceError) as exc2:
        mod.to(device="meta")
    assert exc2.value.code == "R0702"
    assert "meta" in exc2.value.message
    assert "(cpu, cuda)" in exc2.value.message

    with pytest.raises(rumc.RumDeviceError) as exc3:
        mod(torch.ones(2, device="meta"))
    assert exc3.value.code == "R0702"
    assert "meta" in exc3.value.message
    assert "(cpu, cuda)" in exc3.value.message
