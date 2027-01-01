"""CUDA conformance for the finite linear runtime."""

import pytest
import rumc
import torch

pytestmark = pytest.mark.cuda
APPLY = "def a : (Bool -> Bool) -> Bool -> Bool = fun f: Bool -> Bool. fun x: Bool. f x"
TRACE = "def h : ((Bool -> Bool) -> Bool) -> Bool = fun f: (Bool -> Bool) -> Bool. f (fun x: Bool. x)"
DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16]


@pytest.fixture(autouse=True, scope="module")
def cuda_required():
    assert torch.cuda.is_available(), "CUDA suite requires a usable CUDA device"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 3, 128])
def test_cuda_matrix(dtype, batch):
    dev = torch.device("cuda")
    module = rumc.compile(APPLY, device=dev, dtype=dtype)
    w = torch.eye(2, device=dev, dtype=dtype).flip(0).expand(batch, 2, 2)
    x = torch.arange(2 * batch, device=dev, dtype=dtype).reshape(batch, 2)
    out = module(w, x)
    assert out.device == x.device and out.dtype == dtype
    torch.testing.assert_close(out, x.flip(-1), rtol=0, atol=0)
    torch.testing.assert_close(module(w[0], x[0]), x[0].flip(-1), rtol=0, atol=0)


def test_cuda_fullgraph_export_and_no_sync():
    mod = rumc.compile(TRACE, device="cuda")
    w = torch.arange(24.0, device="cuda").reshape(3, 2, 4)
    expected = w[..., 0] + w[..., 3]
    compiled = torch.compile(mod, fullgraph=True)
    export = torch.export.export(mod, (w,)).module()
    # Warm compilation and allocation before running the sync check.
    compiled(w)
    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        values = (mod(w), compiled(w), export(w))
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    for v in values:
        torch.testing.assert_close(v, expected, rtol=0, atol=0)


def test_cuda_frozen_transfer():
    source = "def yes : Bool = true"
    first = rumc.compile(source)
    second = rumc.compile(source)
    moved = first.to(device="cuda", dtype=torch.float64)
    assert second().device.type == "cpu" and second().dtype == torch.float32
    expected = torch.tensor([1.0, 0.0], device="cuda", dtype=torch.float64)
    torch.testing.assert_close(moved(), expected, rtol=0, atol=0)
    moved.load_state_dict(moved.state_dict())


GUARD = """def guard : Bool -> Bool -> Bool =
  fun hazard: Bool. fun go: Bool.
    if hazard then (if go then false else false) else go"""


def _matrix(device, batch, dtype):
    model = rumc.compile(GUARD, device=device, dtype=dtype)
    rows = torch.arange(batch, device=device, dtype=torch.int64)
    danger = ((rows % 3) + 1).to(dtype) / 4
    go = ((rows % 5) + 1).to(dtype) / 8
    h = torch.stack((danger, 1 - danger), dim=-1)
    x = torch.stack((go, 1 - go), dim=-1)
    permitted = (1 - danger) * go
    expected = torch.stack((permitted, 1 - permitted), dim=-1)
    out = model(h, x)
    assert out.dtype == dtype and out.device == h.device
    assert torch.equal(out, expected) and torch.equal(model(h[0], x[0]), expected[0])


@pytest.mark.parametrize("batch", [1, 3, 128])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16]
)
def test_cuda_guard_matrix(batch, dtype):
    _matrix("cuda", batch, dtype)


def test_cuda_guard_graph_capture_no_sync():
    m = rumc.compile(GUARD, device="cuda")
    xs = (
        torch.tensor([[0.25, 0.75]], device="cuda"),
        torch.tensor([[0.5, 0.5]], device="cuda"),
    )
    expected = m(*xs)
    compiled = torch.compile(m, fullgraph=True)
    exported = torch.export.export(m, xs).module()
    compiled(*xs)
    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        ys = m(*xs), compiled(*xs), exported(*xs)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    assert all(torch.equal(y, expected) for y in ys)


def test_cuda_forced_commuting_gradients():
    source = """def c : Bool -> Bool -> Bool =
     fun b: Bool. fun x: Bool.
     (if b then (fun p: Bool. p) else (fun q: Bool. if q then false else true))
     (if x then false else true)"""
    mod = rumc.compile(source, device="cuda", dtype=torch.float64, max_dense_elems=2)
    assert mod.lir().count("IfRegion(") == 3
    b = torch.tensor([0.7, 0.3], device="cuda", dtype=torch.float64, requires_grad=True)
    x = torch.tensor([0.4, 0.6], device="cuda", dtype=torch.float64, requires_grad=True)
    expected = b[0] * x.flip(0) + b[1] * x
    torch.testing.assert_close(mod(b, x), expected)
    torch.testing.assert_close(
        torch.autograd.functional.jacobian(mod, (b, x)),
        (torch.stack((x.flip(0), x), dim=1), torch.stack((b.flip(0), b))),
    )


_NAT_STEP = "def f:Nat->Bool->Bool = fun n:Nat. fun x:Bool. iter n {zero=>x;succ y=>if y then false else true}"
_NAT_SUM = "def f:Nat->Nat->Nat = fun n:Nat. fun x:Nat. iter n {zero=>x;succ y=>succ y}"
_NAT_MIX = """def f:Bool->Nat->Nat = fun b:Bool. fun x:Nat.
(if b then (fun p:Nat. p) else (fun q:Nat. succ q)) (succ x)"""


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 3, 128])
def test_cuda_nat_matrix(dtype, batch):
    device = "cuda"
    count = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype).expand(batch, 3)
    x = torch.tensor([0.5, 0.25], device=device, dtype=dtype).expand(batch, 2)
    for src, expected in (
        (_NAT_STEP, [0.375, 0.375]),
        (_NAT_SUM, [0.125, 0.3125, 0.25, 0.0625]),
    ):
        mod = rumc.compile(src, device=device, dtype=dtype)
        y = mod(count, x)
        gold = torch.tensor(expected, device=device, dtype=dtype).expand(batch, -1)
        assert y.dtype == dtype and y.device == x.device
        torch.testing.assert_close(y, gold, rtol=0, atol=0)


@pytest.mark.parametrize("src", [_NAT_SUM, _NAT_STEP, _NAT_MIX])
def test_cuda_nat_capture_and_no_sync(src, request):
    request.addfinalizer(torch._dynamo.reset)
    torch._dynamo.reset()
    mod = rumc.compile(src, device="cuda")
    compiled = torch.compile(mod, fullgraph=True, dynamic=False)
    for length in (1, 3, 7):
        x = torch.arange(1, length + 1, device="cuda", dtype=torch.float32)
        y = torch.tensor([0.75, 0.25], device="cuda")
        inputs = (y, x) if src == _NAT_MIX else (x, y)
        gold = mod(*inputs)
        exported = torch.export.export(mod, inputs).module()
        compiled(*inputs)
        exported(*inputs)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            checked = (mod(*inputs), compiled(*inputs), exported(*inputs))
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        for actual in checked:
            torch.testing.assert_close(actual, gold, rtol=0, atol=0)


@pytest.mark.cuda
def test_type_only_device_replay():
    cpu = rumc.compile(
        "def yes: Bool = true",
        mode="type_only",
        generator=torch.Generator(device="cpu").manual_seed(124),
    )
    gpu = rumc.compile(
        "def yes: Bool = true",
        mode="type_only",
        device="cuda",
        generator=torch.Generator(device="cpu").manual_seed(124),
    )
    assert torch.equal(cpu(), gpu().cpu())
    gpu.set_mode("frozen")
    with pytest.raises(rumc.RumModeError, match="R0703"):
        gpu.set_mode("type_only", generator=torch.Generator(device="cuda"))
    assert gpu.mode == "frozen" and not list(gpu.parameters())


_LINKED_ITER = """extern h:Vec[4]->Vec[4]
def repeat:Nat->Vec[4]->Vec[4]=fun n:Nat.fun x:Vec[4].
iter n {zero=>x;succ y=>h y}"""


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 3, 128])
def test_cuda_linked_matrix_and_replay(dtype, batch):
    x = torch.arange(batch * 4, dtype=dtype, device="cuda").reshape(batch, 4)
    n = torch.tensor([0.125, 0.25, 0.625], device="cuda", dtype=dtype).expand(batch, 3)
    hole = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        hole.weight.copy_(torch.eye(4).flip(0))
        module = rumc.link(_LINKED_ITER, {"h": hole}, device="cuda", dtype=dtype).eval()
        result = module(n, x)
        assert result.dtype == dtype and result.device == x.device
        torch.testing.assert_close(result, 0.75 * x + 0.25 * x.flip(-1))
        module.load_state_dict(module.state_dict())
        assert torch.equal(result, module(n, x))


@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_type_only_replay(dtype):
    source = "def neg:Bool->Bool=fun b:Bool.if b then false else true"

    def weights(device):
        module = rumc.compile(
            source,
            mode="type_only",
            device=device,
            dtype=dtype,
            generator=torch.Generator(device="cpu").manual_seed(73),
        )
        params = tuple(p.detach().cpu() for p in module.parameters())
        assert len(params) == 2 and all(p.dtype == dtype for p in params)
        return params

    rng = torch.Generator(device="cpu").manual_seed(73)
    reference = tuple(
        torch.randn(2, device="cpu", dtype=torch.float64, generator=rng).to(dtype)
        for _ in range(2)
    )
    first = weights("cuda")
    second = weights("cuda")
    for a, b, expected in zip(first, second, reference, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, expected)
    if dtype in (torch.float32, torch.float64):
        for a, b in zip(first, weights("cpu"), strict=True):
            assert torch.equal(a, b)
    else:
        with pytest.raises(rumc.RumDeviceError, match="R0702"):
            weights("cpu")


def _traceable_hole(kind):
    nn = torch.nn
    if kind == "linear":
        return nn.Linear(4, 4)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    return nn.Sequential(
        nn.Unflatten(1, (1, 2, 2)),
        nn.Conv2d(1, 2, 1),
        nn.ReLU(),
        nn.Conv2d(2, 1, 1),
        nn.Flatten(),
    )


@pytest.mark.parametrize("kind", ["linear", "mlp", "conv"])
@torch.no_grad()
def test_cuda_linked_capture_no_sync(kind, request):
    request.addfinalizer(torch._dynamo.reset)
    torch._dynamo.reset()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        hole = _traceable_hole(kind)
    model = rumc.link(_LINKED_ITER, {"h": hole}, device="cuda").eval()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    for length in (1, 3, 7):
        count = torch.arange(1, length + 1, device="cuda", dtype=torch.float32).expand(
            3, -1
        )
        count = count / count.sum(-1, keepdim=True)
        x = torch.linspace(0.0, 1.0, 12, device="cuda").reshape(3, 4)
        state = x
        expected = count[:, :1] * state
        for i in range(1, length):
            state = hole(state)
            expected = expected + count[:, i : i + 1] * state
        exported = torch.export.export(model, (count, x)).module()
        compiled(count, x)
        exported(count, x)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            actual = (model(count, x), compiled(count, x), exported(count, x))
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        for output in actual:
            torch.testing.assert_close(output, expected)


def test_linker_state_cuda():
    from test_linker_state import run_linker_state

    run_linker_state("cuda")


def test_cuda_certificate_round_trip():
    from test_certificates import check_frozen_round_trip_and_rejection

    check_frozen_round_trip_and_rejection("cuda")


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float32),
        ("cpu", torch.float64),
        ("cuda", torch.float32),
        ("cuda", torch.float64),
        ("cuda", torch.float16),
        ("cuda", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("batch", [1, 3, 128])
def test_device_dtype_matrix_against_cpu_f64(device, dtype, batch):
    from tolerances import tolerance_for

    rtol, atol = tolerance_for(dtype)
    rows = torch.arange(batch, dtype=torch.int64)
    p_f64 = ((rows % 5) + 1).to(torch.float64) / 8.0
    q_f64 = ((rows % 7) + 1).to(torch.float64) / 10.0
    b_f64 = torch.stack((p_f64, 1.0 - p_f64), dim=-1)
    x_f64 = torch.stack((q_f64, 1.0 - q_f64), dim=-1)
    n_f64 = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64).expand(batch, 3)

    # Guard program reference on CPU float64.
    ref_guard = rumc.compile(GUARD, device="cpu", dtype=torch.float64)
    gold_guard = ref_guard(b_f64, x_f64)
    mod_guard = rumc.compile(GUARD, device=device, dtype=dtype)
    out_guard = mod_guard(b_f64.to(device=device, dtype=dtype), x_f64.to(device=device, dtype=dtype))
    assert out_guard.device.type == device and out_guard.dtype == dtype
    torch.testing.assert_close(out_guard.cpu().to(torch.float64), gold_guard, rtol=rtol, atol=atol)

    # Nat iteration program reference on CPU float64.
    ref_nat = rumc.compile(_NAT_STEP, device="cpu", dtype=torch.float64)
    gold_nat = ref_nat(n_f64, x_f64)
    mod_nat = rumc.compile(_NAT_STEP, device=device, dtype=dtype)
    out_nat = mod_nat(n_f64.to(device=device, dtype=dtype), x_f64.to(device=device, dtype=dtype))
    assert out_nat.device.type == device and out_nat.dtype == dtype
    torch.testing.assert_close(out_nat.cpu().to(torch.float64), gold_nat, rtol=rtol, atol=atol)

    # Linked program reference on CPU float64.
    vx_f64 = torch.linspace(-1.0, 1.0, batch * 4, dtype=torch.float64).reshape(batch, 4)
    with torch.no_grad():
        weight = torch.tensor(
            [
                [0.5, -0.25, 0.125, 0.0],
                [0.25, 0.5, -0.125, 0.25],
                [0.0, 0.25, 0.5, -0.25],
                [-0.125, 0.0, 0.25, 0.5],
            ],
            dtype=torch.float64,
        )
        ref_hole = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        ref_hole.weight.copy_(weight)
        ref_link = rumc.link(_LINKED_ITER, {"h": ref_hole}, device="cpu", dtype=torch.float64).eval()
        gold_link = ref_link(n_f64, vx_f64)

        hole = torch.nn.Linear(4, 4, bias=False, dtype=dtype)
        hole.weight.copy_(weight.to(dtype))
        mod_link = rumc.link(_LINKED_ITER, {"h": hole}, device=device, dtype=dtype).eval()
        out_link = mod_link(
            n_f64.to(device=device, dtype=dtype), vx_f64.to(device=device, dtype=dtype)
        )
        assert out_link.device.type == device and out_link.dtype == dtype
        torch.testing.assert_close(
            out_link.cpu().to(torch.float64), gold_link, rtol=rtol, atol=atol
        )


def test_cuda_check_compile_and_breaking_hole(request):
    from rumc.diagnostics import check_compile

    request.addfinalizer(torch._dynamo.reset)
    torch._dynamo.reset()

    check_compile(rumc.compile(TRACE, device="cuda"))
    check_compile(rumc.compile(GUARD, device="cuda"))
    for kind in ("linear", "mlp", "conv"):
        hole = _traceable_hole(kind)
        model = rumc.link(_LINKED_ITER, {"h": hole}, device="cuda").eval()
        for length in (1, 3, 7):
            count = torch.arange(1, length + 1, device="cuda", dtype=torch.float32).expand(2, -1)
            count = count / count.sum(-1, keepdim=True)
            x = torch.linspace(0.0, 1.0, 8, device="cuda").reshape(2, 4)
            check_compile(model, count, x)

    class BreakingHole(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch._dynamo.graph_break()
            return x

    broken = rumc.link(_LINKED_ITER, {"h": BreakingHole()}, device="cuda").eval()
    with pytest.raises(rumc.RumLinkError) as exc:
        check_compile(broken)
    assert exc.value.code == "R0704"
    assert "hole h" in exc.value.message
