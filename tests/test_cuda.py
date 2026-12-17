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
    h = torch.tensor([0.25, 0.75], device=device, dtype=dtype).expand(batch, 2)
    x = torch.tensor([0.5, 0.5], device=device, dtype=dtype).expand(batch, 2)
    expected = torch.tensor([0.375, 0.625], device=device, dtype=dtype).expand(batch, 2)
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
