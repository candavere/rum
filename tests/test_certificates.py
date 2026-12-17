"""Check certificate decisions at the PyTorch module boundary."""

import io
import subprocess
import sys
from dataclasses import replace

import pytest
import rumc
import torch
from rumc._certificate import certificate_hash
from rumc.lir import RUM_IR_VERSION, canonical
from torch import nn

CORE = "def main : Bool = true"
EXTERN = "extern h:Vec[2]->Vec[2] def run:Vec[2]->Vec[2]=h"


def test_saved_metadata_and_hash(monkeypatch):
    first = rumc.compile(CORE)
    saved = first.state_dict()
    meta = saved["_extra_state"]
    ir = canonical(first.layout)
    assert ir[:4] == RUM_IR_VERSION.to_bytes(4, "little")
    assert ir == canonical(rumc.compile(CORE, dtype=torch.float64).layout)
    assert meta["hash"] == first.certify()["hash"] == certificate_hash(ir)
    fresh_process = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import rumc; from rumc.lir import canonical; "
                f"m=rumc.compile({CORE!r}); print(canonical(m.layout).hex()); "
                "print(m.certify()['hash'])"
            ),
        ],
        text=True,
    )
    assert fresh_process.splitlines() == [ir.hex(), meta["hash"]]
    assert certificate_hash(ir, b"first") != certificate_hash(ir, b"second")
    monkeypatch.setattr(rumc, "__version__", "999.0")
    second = rumc.compile(CORE)
    second.load_state_dict(saved)
    assert second.certify()["rumc_version"] == "999.0"
    assert second.certify()["hash"] == meta["hash"]
    meta["hash"] = "0" * 64
    with pytest.raises(rumc.CertificateError):
        second.load_state_dict(saved)
    monkeypatch.setattr(rumc.lir, "RUM_IR_VERSION", RUM_IR_VERSION + 1)
    later_ir = rumc.compile(CORE)
    later_ir.load_state_dict(saved)
    assert later_ir.certify()["loaded_ir_version"] == RUM_IR_VERSION
    assert later_ir.certify()["ir_version"] == RUM_IR_VERSION + 1
    assert later_ir.certify()["hash"] != meta["hash"]
    name = next(n for n in saved if n != "_extra_state")
    saved[name].view(-1)[0] += 1
    with pytest.raises(rumc.CertificateError):
        later_ir.load_state_dict(saved)
    assert later_ir.certify()["status"] == "valid"


def check_frozen_round_trip_and_rejection(device):
    model = rumc.compile(CORE, device=device)
    wire = io.BytesIO()
    torch.save(model.state_dict(), wire)
    wire.seek(0)
    saved = torch.load(wire, weights_only=True)
    other = rumc.compile(CORE, device=device)
    other.load_state_dict(saved)
    assert other.certify()["status"] == "valid"
    name = next(n for n in saved if n != "_extra_state")
    saved[name].view(-1)[0] += 1
    try:
        other.load_state_dict(saved)
    except rumc.CertificateError:
        pass
    else:
        raise AssertionError("modified frozen buffer was accepted")
    assert other.certify()["status"] == "valid"


def test_certificate_inspects_weights():
    model = rumc.compile(CORE, mode="trainable")
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] += 1
    assert model.certify()["status"] == "modified"
    assert model.certify()["max_abs_deviation"] == 1
    model = rumc.compile(CORE, mode="type_only", generator=torch.Generator())
    assert model.certify()["status"] == "type_only"


def test_proof_and_export():
    compiled = rumc.compile(CORE)
    cert = compiled.certify()
    assert cert["externs"] == [] and cert["scope"] == "paper_theorem"
    assert cert["proof"] == "paper_and_tests" and "proof_check" not in cert
    assert torch.equal(torch.export.export(compiled, ()).module()(), compiled())
    linked = rumc.link(EXTERN, {"h": nn.Identity()})
    cert = linked.certify()
    assert cert["externs"] == ["h"] and cert["scope"] == "beyond_paper_theorems"
    assert cert["proof"] == "tests_only"
    linked.load_state_dict(linked.state_dict())
    x = torch.tensor([0.2, 0.9])
    assert torch.equal(torch.export.export(linked, (x,)).module()(x), linked(x))


def test_frozen_round_trip_and_rejection():
    check_frozen_round_trip_and_rejection("cpu")


def test_hash_covers_buffer_entries():
    layout = rumc.compile(CORE).layout
    original = layout.buffers[0]
    alternative = replace(original, entries=((1, 1),))
    changed = replace(layout, buffers=(alternative, *layout.buffers[1:]))
    assert certificate_hash(canonical(layout)) != certificate_hash(canonical(changed))


def test_fails_closed_without_replay():
    model = rumc.compile(CORE)
    saved = model.state_dict()
    saved["_extra_state"]["proof"] = "lean"
    saved["_extra_state"]["derivation"] = b"unverified"
    with pytest.raises(rumc.CertificateError):
        model.load_state_dict(saved)
    assert model.certify()["proof"] == "paper_and_tests"


def test_modified_live_frozen_is_detected_without_repair():
    model = rumc.compile(CORE, store=rumc.BufferStore())
    saved = model.state_dict()
    live = next(x for name, x in model.named_buffers() if name != "_target")
    live.view(-1)[0] += 1
    assert model.certify()["status"] == "modified"
    with pytest.raises(rumc.CertificateError):
        model.load_state_dict(saved)
    assert model.certify()["status"] == "modified"


def test_trainable_ir_migration_checks_before_writing(monkeypatch):
    old = rumc.compile(CORE, mode="trainable")
    exact = old.state_dict()
    with torch.no_grad():
        next(old.parameters()).view(-1)[0] += 1
    changed = old.state_dict()
    same_ir = rumc.compile(CORE, mode="trainable")
    same_ir.load_state_dict(changed)
    assert same_ir.certify()["status"] == "modified"
    monkeypatch.setattr(rumc.lir, "RUM_IR_VERSION", RUM_IR_VERSION + 1)
    new = rumc.compile(CORE, mode="trainable")
    with torch.no_grad():
        next(new.parameters()).view(-1)[0] += 3
    before = new.state_dict()
    before_cert = new.certify()
    try:
        new.load_state_dict(changed)
    except rumc.CertificateError:
        pass
    else:
        raise AssertionError("cross-IR load accepted modified weights")
    assert new.certify() == before_cert
    assert all(
        torch.equal(v, new.state_dict()[n])
        for n, v in before.items()
        if isinstance(v, torch.Tensor)
    )
    wrong_dtype = {
        n: v.double() if isinstance(v, torch.Tensor) else v for n, v in exact.items()
    }
    with pytest.raises(rumc.CertificateError):
        new.load_state_dict(wrong_dtype)
    assert new.certify() == before_cert
    new.load_state_dict(exact)
    assert new.certify()["status"] == "valid"
    assert new.certify()["loaded_ir_version"] == RUM_IR_VERSION


def test_random_control_ir_migration_checks_weights(monkeypatch):
    def control(seed):
        return rumc.compile(
            CORE, mode="type_only", generator=torch.Generator().manual_seed(seed)
        )

    saved = control(11).state_dict()
    same_ir = control(12)
    same_ir.load_state_dict(saved)
    for n, weight in same_ir.named_parameters():
        assert torch.equal(weight, saved[n])
    monkeypatch.setattr(rumc.lir, "RUM_IR_VERSION", RUM_IR_VERSION + 1)
    new = control(12)
    before = new.state_dict()
    with pytest.raises(rumc.CertificateError):
        new.load_state_dict(saved)
    assert new.certify()["status"] == "type_only"
    assert "loaded_ir_version" not in new.certify()
    for n, weight in new.named_parameters():
        assert torch.equal(weight, before[n])
