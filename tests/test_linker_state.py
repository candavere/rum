"""Exercise shared buffers across link, switch, save, and release."""

import gc

import pytest
import rumc
import torch
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    rule,
    run_state_machine_as_test,
)

NOT = "def neg: Bool -> Bool = fun b: Bool. if b then false else true"


def generator():
    return torch.Generator(device="cpu").manual_seed(519)


def run_linker_state(device):
    class State(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            self.store = rumc.BufferStore()
            self.modules = [None, None, None]
            self.saved = [None, None, None]
            self.x = torch.eye(2, device=device)
            self.expected = self.x.flip(-1)

        @rule(i=st.integers(0, 2))
        def link_or_drop(self, i):
            if self.modules[i] is None:
                self.modules[i] = rumc.link(NOT, {}, device=device, store=self.store)
            else:
                self.modules[i] = None
                gc.collect()

        @rule(
            i=st.integers(0, 2),
            mode=st.sampled_from(("frozen", "trainable", "type_only")),
        )
        def switch(self, i, mode):
            m = self.modules[i]
            if m is not None:
                m.set_mode(mode, generator=generator() if mode == "type_only" else None)

        @rule(i=st.integers(0, 2))
        def train(self, i):
            m = self.modules[i]
            if m is not None and m.mode != "frozen":
                opt = torch.optim.SGD(m.parameters(), lr=0.125)
                m(self.x).sum().backward()
                opt.step()
                opt.zero_grad(set_to_none=True)

        @rule(i=st.integers(0, 2))
        def save(self, i):
            m = self.modules[i]
            if m is not None:
                self.saved[i] = (m.mode, m.state_dict())

        @rule(i=st.integers(0, 2), corrupt=st.booleans())
        def load(self, i, corrupt):
            m = self.modules[i]
            entry = self.saved[i]
            if m is None or entry is None:
                return
            mode, saved = entry
            snap = saved.copy()
            before = m.state_dict()
            if corrupt:
                snap["compiled._extra_state"] = {"mode": "invalid"}
            if corrupt or mode != m.mode:
                with pytest.raises(rumc.CertificateError):
                    m.load_state_dict(snap)
                for k, expected in before.items():
                    actual = m.state_dict()[k]
                    assert (
                        torch.equal(actual, expected)
                        if isinstance(expected, torch.Tensor)
                        else actual == expected
                    )
            else:
                m.load_state_dict(snap)
                for k, expected in snap.items():
                    actual = m.state_dict()[k]
                    assert (
                        torch.equal(actual, expected)
                        if isinstance(expected, torch.Tensor)
                        else actual == expected
                    )

        @invariant()
        def check_holders(self):
            live = [m for m in self.modules if m is not None]
            if not live:
                return
            frozen = [m for m in live if m.mode == "frozen"]
            sample = live[0].compiled
            for name in sample.state_dict():
                if name == "_extra_state":
                    continue
                key = (sample.layout.hash, name, self.x.device, self.x.dtype)
                assert self.store.refcount(key) == len(frozen)
                addresses = {getattr(m.compiled, name).data_ptr() for m in frozen}
                assert len(addresses) <= 1
                for m in live:
                    if m.mode != "frozen":
                        assert getattr(m.compiled, name).data_ptr() not in addresses
            for m in frozen:
                assert torch.equal(m(self.x), self.expected)

    run_state_machine_as_test(
        State,
        settings=settings(
            max_examples=20,
            stateful_step_count=18,
            deadline=None,
            derandomize=True,
            database=None,
        ),
    )


def test_linker_state_cpu():
    run_linker_state("cpu")


def test_refreeze_reservation_rollback(monkeypatch):
    store = rumc.BufferStore()
    first = rumc.link(NOT, {}, store=store)
    second = rumc.link(NOT, {}, store=store, mode="type_only", generator=generator())
    x = torch.eye(2)
    keys = [
        (first.compiled.layout.hash, n, x.device, x.dtype)
        for n, _ in first.compiled.named_buffers()
        if n != "_target"
    ]
    assert len(keys) == 2 and all(store.refcount(k) == 1 for k in keys)
    before = second(x).clone()
    acquire = store.acquire
    count = 0

    def fail(key, build):
        nonlocal count
        count += 1
        if count == 2:
            assert sorted(store.refcount(k) for k in keys) == [1, 2]
            raise RuntimeError("second acquisition failed")
        return acquire(key, build)

    with monkeypatch.context() as patch:
        patch.setattr(store, "acquire", fail)
        with pytest.raises(RuntimeError, match="second acquisition"):
            second.set_mode("frozen")
    assert second.mode == "type_only" and torch.equal(second(x), before)
    assert all(store.refcount(k) == 1 for k in keys)
    assert torch.equal(first(x), x.flip(-1))
    second.set_mode("frozen")
    assert all(store.refcount(k) == 2 for k in keys)
    old = first.compiled
    second.double()
    assert all(store.refcount(k) == 1 for k in keys)
    assert torch.equal(second(x.double()), x.flip(-1).double())
    del first, old
    gc.collect()
    assert all(store.refcount(k) == 0 for k in keys)


def test_private_edit_and_load_leave_frozen_peer_unchanged():
    store = rumc.BufferStore()
    a = rumc.link(NOT, {}, store=store)
    b = rumc.link(NOT, {}, store=store)
    x = torch.eye(2)
    b.set_mode("trainable")
    p = next(b.parameters())
    with torch.no_grad():
        p.add_(2)
    assert torch.equal(a(x), x.flip(-1))
    snap = b.state_dict()
    b.set_mode("frozen")
    corrupt = b.state_dict()
    name = next(n for n in corrupt if n != "compiled._extra_state")
    corrupt[name].add_(1)
    rejected = False
    try:
        b.load_state_dict(corrupt)
    except rumc.CertificateError:
        rejected = True
    assert rejected and torch.equal(a(x), x.flip(-1))
    b.set_mode("trainable")
    b.load_state_dict(snap)
    assert all(
        torch.equal(b.state_dict()[n], v)
        for n, v in snap.items()
        if isinstance(v, torch.Tensor)
    )


def test_new_link_after_release_reuses_live_peer_buffers():
    store = rumc.BufferStore()
    a = rumc.link(NOT, {}, store=store)
    b = rumc.link(NOT, {}, store=store)
    b.set_mode("trainable")
    c = rumc.link(NOT, {}, store=store)
    assert all(
        p.data_ptr() == q.data_ptr()
        for (n, p), (_, q) in zip(
            a.compiled.named_buffers(), c.compiled.named_buffers(), strict=True
        )
        if n != "_target"
    )


@pytest.mark.parametrize("after_bind", [False, True])
def test_refreeze_publication_failure_restores_parameters_and_holders(
    monkeypatch, after_bind
):
    store = rumc.BufferStore()
    peer = rumc.link(NOT, {}, store=store)
    target = rumc.link(NOT, {}, store=store, mode="trainable")
    x = torch.eye(2)
    keys = [
        (peer.compiled.layout.hash, n, x.device, x.dtype)
        for n, _ in peer.compiled.named_buffers()
        if n != "_target"
    ]
    prior = tuple(p.data_ptr() for p in target.parameters())
    values = target(x).clone()
    bind = store.bind

    def fail(owner, held):
        if owner is target.compiled:
            if after_bind:
                bind(owner, held)
            raise RuntimeError("publication failed")
        bind(owner, held)

    with monkeypatch.context() as patch:
        patch.setattr(store, "bind", fail)
        with pytest.raises(RuntimeError, match="publication failed"):
            target.set_mode("frozen")
    assert target.mode == "trainable"
    assert tuple(p.data_ptr() for p in target.parameters()) == prior
    assert torch.equal(target(x), values)
    assert [store.refcount(k) for k in keys] == [1, 1]
    assert torch.equal(peer(x), x.flip(-1))
    target.set_mode("frozen")
    assert [store.refcount(k) for k in keys] == [2, 2]


@pytest.mark.parametrize("nested", [False, True])
def test_bad_linked_hole_load_does_not_change_compiled_state(nested):
    linked = rumc.link(
        "extern h:Bool->Bool def go:Bool->Bool=fun b:Bool. if b then h true else false",
        {"h": torch.nn.Linear(2, 2)},
        mode="trainable",
    )
    host = torch.nn.Sequential(linked) if nested else linked
    before = {
        key: (v.clone() if isinstance(v, torch.Tensor) else v)
        for key, v in host.state_dict().items()
    }
    proposed = before.copy()
    prefix = "0." if nested else ""
    key = next(
        k
        for k, v in before.items()
        if k.startswith(prefix + "compiled.") and isinstance(v, torch.Tensor)
    )
    proposed[key] = before[key] + 1
    proposed[prefix + "holes.h.weight"] = torch.zeros((3, 3))
    identities = tuple(p.data_ptr() for p in host.parameters())
    with pytest.raises(RuntimeError, match="size mismatch"):
        host.load_state_dict(proposed)
    assert tuple(p.data_ptr() for p in host.parameters()) == identities
    for k, v in before.items():
        actual = host.state_dict()[k]
        assert torch.equal(actual, v) if isinstance(v, torch.Tensor) else actual == v
    proposed[prefix + "holes.h.weight"] = before[prefix + "holes.h.weight"]
    host.load_state_dict(proposed)
    assert torch.equal(host.state_dict()[key], proposed[key])


def test_ordinary_hole_preflight_preserves_non_strict_and_custom_loader():
    linked = rumc.link(
        "extern h:Bool->Bool def go:Bool->Bool=fun b:Bool. if b then h true else false",
        {"h": torch.nn.Linear(2, 2)},
        mode="trainable",
    )
    incomplete = linked.state_dict()
    missing = "holes.h.bias"
    original_bias = incomplete.pop(missing).clone()
    assert linked.load_state_dict(incomplete, strict=False).missing_keys == [missing]
    assert torch.equal(linked.state_dict()[missing], original_bias)

    def adapt(_module, incoming, prefix, *_args):
        # User hook owns its tensor conversion and must run once, not in preflight.
        incoming[prefix + "weight"] = incoming[prefix + "weight"][:2, :2]
        calls.append(prefix)

    calls = []
    with linked.holes["h"].register_load_state_dict_pre_hook(adapt):
        state = linked.state_dict()
        state["holes.h.weight"] = torch.ones((3, 3))
        linked.load_state_dict(state)
    assert calls == ["holes.h."]
    assert torch.equal(linked.state_dict()["holes.h.weight"], torch.ones((2, 2)))


@pytest.mark.parametrize("mode", ["trainable", "type_only"])
@pytest.mark.parametrize("after_bind", [False, True])
def test_private_switch_release_failure_preserves_frozen_state(
    monkeypatch, mode, after_bind
):
    store = rumc.BufferStore()
    peer = rumc.link(NOT, {}, store=store)
    target = rumc.link(NOT, {}, store=store)
    x = torch.eye(2)
    tensors = [(n, v) for n, v in target.compiled.named_buffers() if n != "_target"]
    keys = [(target.compiled.layout.hash, n, x.device, x.dtype) for n, _ in tensors]
    gen = generator() if mode == "type_only" else None
    previous_rng = None if gen is None else gen.get_state()
    bind = store.bind

    def fail(owner, held):
        if owner is target.compiled:
            if after_bind:
                bind(owner, held)
            raise RuntimeError("release failed")
        bind(owner, held)

    with monkeypatch.context() as patch:
        patch.setattr(store, "bind", fail)
        with pytest.raises(RuntimeError, match="release failed"):
            target.set_mode(mode, generator=gen)
    assert target.mode == "frozen" and not list(target.parameters())
    assert all(getattr(target.compiled, n) is v for n, v in tensors)
    assert all(store.refcount(k) == 2 for k in keys)
    assert torch.equal(peer(x), x.flip(-1)) and torch.equal(target(x), peer(x))
    if gen is not None:
        assert torch.equal(gen.get_state(), previous_rng)
    target.set_mode(mode, generator=gen)
    assert all(store.refcount(k) == 1 for k in keys)


def test_generic_parent_keeps_non_strict_hole_key_rules():
    linked = rumc.link(
        "extern h:Bool->Bool def go:Bool->Bool=fun b:Bool. if b then h true else false",
        {"h": torch.nn.Linear(2, 2)},
        mode="trainable",
    )
    parent = torch.nn.Sequential(linked)
    snapshot = parent.state_dict()
    missing, extra = "0.holes.h.bias", "0.holes.h.unknown"
    bias = snapshot.pop(missing).clone()
    snapshot[extra] = torch.zeros(1)
    key = next(
        k
        for k, v in snapshot.items()
        if k.startswith("0.compiled.") and isinstance(v, torch.Tensor)
    )
    snapshot[key] = snapshot[key] + 1
    result = parent.load_state_dict(snapshot, strict=False)
    assert result.missing_keys == [missing] and result.unexpected_keys == [extra]
    assert torch.equal(parent.state_dict()[missing], bias)
    assert torch.equal(parent.state_dict()[key], snapshot[key])
