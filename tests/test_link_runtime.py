"""Verify link-time boundaries and execution against explicit tensor formulas."""

import pytest
import rumc
import torch
from rumc.diagnostics import check_compile
from rumc.linker import link
from torch import nn

BOOL = "extern h:Bool->Bool "
VEC = "extern h:Vec[2]->Vec[2] "
DIRECT = VEC + "def run:Vec[2]->Vec[2]=h"
ITER = (
    VEC
    + "def run:Nat->Vec[2]->Vec[2]=fun n:Nat.fun x:Vec[2].iter n{zero=>x;succ y=>h y}"
)
F64 = torch.float64


class Neg(nn.Module):
    def forward(self, x):
        return x.flip(-1)


class Square(nn.Module):
    def forward(self, x):
        return x.square()


class ActiveDropout(nn.Module):
    def forward(self, x):
        return nn.functional.dropout(x, p=0.5, training=True)


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(()), persistent=False)

    def forward(self, x):
        self.count.add_(1)
        return x


class BreakGraph(nn.Module):
    def forward(self, x):
        torch._dynamo.graph_break()
        return x


@pytest.mark.parametrize(
    "term,first",
    [
        ("h true", 0),
        ("iter 1{zero=>true;succ y=>h y}", 0),
        ("iter 1{zero=>h true;succ y=>if y then false else true}", 1),
    ],
)
def test_relink_same_plan(term, first):
    plan = rumc.compile(BOOL + "def y:Bool=" + term)
    assert "Hole(" in plan.lir()
    assert ("powers=" in plan.lir()) == bool(first)
    with pytest.raises(rumc.RumLinkError, match="h"):
        plan()
    left = link(plan, {"h": nn.Identity()})
    right = link(plan, {"h": Neg()})
    assert torch.equal(left(), torch.eye(2)[first])
    assert torch.equal(right(), torch.eye(2)[1 - first])


@pytest.mark.parametrize("name", ["forward", "items", "parameters", "h"])
def test_hole_names_and_nonlinear_evaluation(name):
    src = f"extern {name}:Vec[2]->Vec[2] def run:Vec[2]->Vec[2]={name}"
    model = link(src, {name: Square()}, bool_outputs="softmax")
    x = torch.tensor([0.2, -0.9])
    assert torch.equal(model(x), x.square())
    assert torch.equal(model(x.expand(3, 2)), x.square().expand(3, 2))


def test_opaque_branch_projection_and_call():
    src = (
        VEC
        + "extern g:Vec[2]->Vec[2] def f:Bool->Vec[2]->Vec[2]=fun b:Bool.if b then h else g"
    )
    model = link(src, {"h": Square(), "g": Neg()}, dtype=F64)
    b = torch.tensor([0.3, 0.7], dtype=F64)
    x = torch.tensor([0.5, -0.2], dtype=F64)
    assert torch.equal(model(b, x), b[0] * x.square() + b[1] * x.flip(-1))
    result = torch.compile(model, backend="eager", fullgraph=True)(b, x)
    assert torch.equal(result, model(b, x))
    projected = link(
        BOOL + "def app:((Bool->Bool)->Bool)->Bool=fun f:(Bool->Bool)->Bool. f h",
        {"h": Neg()},
    )
    k = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    assert torch.equal(projected(k), k[:, 1] + k[:, 2])


def test_opaque_function_capture_rebuilds_columns():
    src = (
        BOOL
        + "def app:Bool->((Bool->Bool)->Bool)->Bool=fun b:Bool.fun f:(Bool->Bool)->Bool.f (fun x:Bool.if b then h x else x)"
    )
    model = link(src, {"h": Neg()})
    k = torch.arange(8, dtype=torch.float32).reshape(2, 4).square()
    b = torch.tensor([0.25, 0.75])
    torch.testing.assert_close(model(b, k), k @ torch.stack((b[1], b[0], b[0], b[1])))


@pytest.mark.parametrize("hole", [ActiveDropout, Update])
def test_stochastic_eval_and_state_updates_are_rejected(hole):
    bad = hole().train()
    rng = torch.get_rng_state()
    with pytest.raises(rumc.RumLinkError, match="R0704.*hole h"):
        link(DIRECT, {"h": bad})
    assert bad.training and torch.equal(rng, torch.get_rng_state())
    if isinstance(bad, Update):
        assert bad.count.item() == 0


def test_training_dropout_and_parent_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        hole = nn.Sequential(nn.Linear(2, 2), nn.Dropout(p=0.5))
        hole[0].eval()
        model = link(DIRECT, {"h": hole}, dtype=F64)
        assert model.holes["h"] is hole and not hole[0].training and hole[1].training
        assert model.holes["h"][0].weight.dtype == F64
        x = torch.ones(32, 2, dtype=F64)
        y = model(x)
        assert y.dtype == F64
        assert not torch.equal(y, model(x))
        y.sum().backward()
        assert hole[0].weight.grad.abs().sum() > 0
        model.eval()
        assert torch.equal(model(x), model(x))
        assert "holes.h.0.weight" in model.state_dict()
        model.load_state_dict(model.state_dict())
        model.set_mode("trainable")
        assert model.compiled.mode == "trainable" and model.holes["h"] is hole
        assert model.float()(x.float()).dtype == torch.float32


def test_link_shape_contract_and_names():
    for bad in ({}, {"h": nn.Identity(), "extra": Neg()}, {"h": object()}):
        with pytest.raises(rumc.RumLinkError, match="R0704"):
            link(DIRECT, bad)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        with pytest.raises(rumc.RumLinkError, match=r"h expected \[2, 2\].*\(2, 3\)"):
            link(DIRECT, {"h": nn.Linear(2, 3)})
    with pytest.raises(rumc.RumLinkError, match="bool_outputs"):
        link(DIRECT, {"h": Neg()}, bool_outputs="sigmoid")


def test_nat_shapes_softmax_and_empty_batches():
    class Repeat(nn.Module):
        def forward(self, x):
            return x.repeat(1, 2)

    nat = "extern h:Nat->Nat def run:Nat->Nat=h"
    model = link(nat, {"h": Repeat()}, bool_outputs="softmax", max_nat_support=6)
    x = torch.tensor([0.1, 1.2, -0.3])
    assert torch.equal(model(x), torch.softmax(x.repeat(2), -1))
    assert model(x.expand(0, 3)).shape == (0, 6)
    with pytest.raises(rumc.RumShapeError, match="R0701.*support"):
        model(torch.ones(4))
    b = link(BOOL + "def run:Bool->Bool=h", {"h": Neg()}, bool_outputs="softmax")
    assert torch.equal(b(x[:2]), x[:2].flip(-1).softmax(-1))
    closed = link("extern h:Bool->Nat def run:Nat=h true", {"h": nn.Identity()})
    assert torch.equal(closed(), torch.eye(2)[0])


def test_graph_break_diagnostic_names_hole():
    check_compile(rumc.compile("def y:Bool=true"))
    check_compile(link(ITER, {"h": Square()}))
    model = link(DIRECT, {"h": BreakGraph()})
    with pytest.raises(rumc.RumLinkError, match=r"hole h breaks torch.compile"):
        check_compile(model)


def test_recurrent_hole_gradients_fullgraph_and_export():
    model = link(ITER, {"h": Square()}, dtype=F64)
    count = torch.tensor([0.1, 0.3, 0.6], dtype=F64, requires_grad=True)
    x = torch.tensor([0.2, -0.4], dtype=F64, requires_grad=True)
    expected = count[0] * x + count[1] * x.square() + count[2] * x.pow(4)
    torch.testing.assert_close(model(count, x), expected)
    assert torch.autograd.gradcheck(model, (count, x))
    assert torch.autograd.gradgradcheck(model, (count, x))
    model.eval()
    check_compile(model, count, x)
    exported = torch.export.export(model, (count, x)).module()
    torch.testing.assert_close(exported(count, x), expected)


@pytest.mark.parametrize("registered", [False, True])
def test_toggle_state_rejected_even_when_two_calls_cancel(registered):
    class Toggle(nn.Module):
        def __init__(self):
            super().__init__()
            if registered:
                self.register_buffer("flag", torch.tensor(True))
            else:
                self.flag = torch.tensor(True)

        def forward(self, x):
            self.flag.logical_not_()
            return x

    hole = Toggle()
    issue = None
    try:
        link(DIRECT, {"h": hole})
    except rumc.RumLinkError as exc:
        issue = exc
    assert issue is not None and issue.code == "R0704" and "updates state" in str(issue)
    assert hole.flag.item()


def test_link_probe_width_is_bounded_independently_of_nat():
    class Prefix(nn.Module):
        def forward(self, x):
            return x[:, :2]

    src = "extern h:Vec[784]->Bool def f:Vec[784]->Bool=h"
    small = rumc.compile(src, max_dense_elems=32)
    issue = None
    try:
        link(small, {"h": Prefix()})
    except rumc.RumError as exc:
        issue = exc
    assert issue is not None and issue.code == "R0402"
    assert all(piece in str(issue) for piece in ("hole h", "784", "32"))
    full = link(src, {"h": Prefix()}, max_nat_support=1)
    x = torch.arange(784, dtype=torch.float32)
    assert torch.equal(full(x), x[:2])


def test_fold_only_opaque_free_iter_subterms():
    src = BOOL + "def f:Bool=h (iter 2 {zero=>true;succ y=>if y then false else true})"
    model = link(src, {"h": Neg()})
    assert "Unfold(" not in model.compiled.lir()
    assert "ConstTensor(" in model.compiled.lir() and "Hole(" in model.compiled.lir()
    assert torch.equal(model(), torch.eye(2)[1])
    for term in (
        "iter 0 {zero=>true;succ y=>h y}",
        "iter 1 {zero=>true;succ y=>if y then true else h true}",
    ):
        p = rumc.compile(BOOL + "def f:Bool=" + term)
        assert "Hole(" in p.lir() and "Unfold(" in p.lir()


def test_nested_state_update_rejected_without_mutating_caller():
    class History(nn.Module):
        def __init__(self, mutate):
            super().__init__()
            self.calls = []
            self.nested = {"history": ([self.calls],)}
            self.mutate = mutate

        def forward(self, x):
            if self.mutate:
                self.nested["history"][0][0].append(x.shape)
            return x

    with torch.no_grad():
        hole = History(True)
        issue = None
        try:
            link(DIRECT, {"h": hole})
        except rumc.RumLinkError as exc:
            issue = exc
        assert issue is not None and issue.code == "R0704" and "updates state" in str(issue)
        assert hole.calls == []
        good = link(DIRECT, {"h": History(False)})
        assert torch.equal(good(torch.ones(2)), torch.ones(2))


@pytest.mark.parametrize("mode", ["as_is", "softmax"])
def test_hole_reports_unsupported_device_at_runtime(mode):
    class WrongDevice(nn.Module):
        def forward(self, x):
            # Link probes use two rows. Only a single example goes off device.
            return x.to("meta") if x.shape[0] == 1 else x

    src = """extern h : Vec[4] -> Vec[4]
def g : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then h x else x"""
    model = rumc.link(src, {"h": WrongDevice()}, bool_outputs=mode)
    with pytest.raises(rumc.RumDeviceError) as err:
        model(torch.tensor([1.0, 0.0]), torch.ones(4))
    assert err.value.code == "R0702"
    assert err.value.message == (
        "hole h expected cpu torch.float32, found meta torch.float32; "
        "supported devices: (cpu, cuda)"
    )


@pytest.mark.parametrize("mode", ["as_is", "softmax"])
def test_hole_rejects_non_strided_output_at_runtime(mode):
    class SparseSingle(nn.Module):
        def forward(self, x):
            return x.to_sparse() if x.shape[0] == 1 else x.t().contiguous().t()

    src = """extern h : Vec[4] -> Vec[4]
def g : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then h x else x"""
    hole = SparseSingle()
    model = rumc.link(src, {"h": hole}, bool_outputs=mode)
    dense = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    strided = hole(dense)
    assert strided.layout == torch.strided and not strided.is_contiguous()
    selector = torch.tensor([[1.0, 0.0]]).expand(3, 2)
    assert torch.equal(model(selector, dense), dense)

    caught: Exception | None = None
    try:
        model(torch.tensor([1.0, 0.0]), torch.ones(4))
    except (rumc.RumLinkError, RuntimeError) as exc:
        caught = exc
    assert isinstance(caught, rumc.RumLinkError), caught
    assert caught.code == "R0704"
    assert caught.message == "hole h expected a strided tensor, found torch.sparse_coo"
