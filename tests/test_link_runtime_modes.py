"""Weight modes must change registration, not the plan or other modules."""

import pytest
import rumc
import torch

YES = "def yes: Bool = true"
NOT = "def neg: Bool -> Bool = fun b: Bool. if b then false else true"


def rng(seed=124):
    return torch.Generator(device="cpu").manual_seed(seed)


def test_trainable_private_and_freeze_reset():
    store = rumc.BufferStore()
    frozen = rumc.compile(YES, store=store)
    trained = rumc.compile(YES, store=store, mode="trainable")
    assert not list(frozen.parameters())
    assert trained.literal.data_ptr() != frozen.literal.data_ptr()
    assert list(trained.parameters()) == [trained.literal]
    assert torch.equal(frozen(), trained())
    opt = torch.optim.SGD(trained.parameters(), lr=0.1)
    trained().sum().backward()
    opt.step()
    assert not torch.equal(frozen(), trained())
    snapshot = trained.state_dict()
    trained.set_mode("frozen")
    assert torch.equal(frozen(), trained())
    assert not any(True for _ in trained.parameters())
    with pytest.raises(rumc.CertificateError):
        trained.load_state_dict(snapshot)
    trained.set_mode("trainable")
    trained.load_state_dict(snapshot)
    assert torch.equal(trained(), snapshot["literal"])
    assert torch.equal(frozen(), torch.tensor([1.0, 0.0]))
    assert trained.double()().dtype == torch.float64


def test_explicit_local_rng_no_global_draw():
    before = torch.get_rng_state()
    first = rumc.compile(YES, mode="type_only", generator=rng())
    second = rumc.compile(YES, dtype=torch.float64)
    second.set_mode("type_only", generator=rng())
    assert torch.equal(first(), second().float())
    assert torch.equal(second(), torch.randn(2, dtype=torch.float64, generator=rng()))
    assert not torch.equal(first(), rumc.compile(YES)())
    assert not torch.equal(
        first(), rumc.compile(YES, mode="type_only", generator=rng(125))()
    )
    assert torch.equal(before, torch.get_rng_state())
    second.set_mode("trainable")
    assert torch.equal(second(), rumc.compile(YES, dtype=torch.float64)())


@pytest.mark.parametrize(
    "mode,gen",
    [("type_only", None), ("trainable", rng()), ("frozen", rng()), ("invalid", None)],
)
def test_invalid_mode_is_atomic(mode, gen):
    m = rumc.compile(YES)
    original = m.literal
    with pytest.raises(rumc.RumModeError, match="R0703"):
        m.set_mode(mode, generator=gen)
    assert m.mode == "frozen" and m.literal is original
    assert not list(m.parameters())


def test_switch_failure_after_first_weight_preserves_module_and_generator(monkeypatch):
    model = rumc.compile(NOT)
    names = [name for name, _ in model.named_buffers() if name != "_target"]
    assert len(names) == 2
    weights = [getattr(model, name) for name in names]
    gen = rng()
    state = gen.get_state()
    draw = torch.randn
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second allocation")
        return draw(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", fail)
    with pytest.raises(RuntimeError, match="second allocation"):
        model.set_mode("type_only", generator=gen)
    assert model.mode == "frozen" and not list(model.parameters())
    assert all(
        getattr(model, key) is weight
        for key, weight in zip(names, weights, strict=True)
    )
    assert torch.equal(gen.get_state(), state)
    assert torch.equal(model(torch.eye(2)), torch.eye(2).flip(-1))
    model.set_mode("trainable")
    assert len(list(model.parameters())) == 2
    model(torch.eye(2)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_type_only_to_trainable_uses_compiled_weights():
    model = rumc.compile(YES, mode="type_only", generator=rng())
    assert not torch.equal(model(), torch.tensor([1.0, 0.0]))
    control = model.literal
    model.set_mode("trainable")
    assert model.literal is not control
    assert torch.equal(model(), torch.tensor([1.0, 0.0]))
    with torch.no_grad():
        model.literal.zero_()
    model.set_mode("trainable")
    assert torch.equal(model(), torch.zeros(2))
    model.set_mode("frozen")
    assert torch.equal(model(), torch.tensor([1.0, 0.0]))
    assert not list(model.parameters())
