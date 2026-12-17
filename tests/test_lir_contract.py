"""Check layout goldens and reject malformed tensor plans."""

from dataclasses import replace

import pytest
from blake3 import blake3
from rumc.errors import RumError
from rumc.frontend import BOOL, Type, check
from rumc.lir import RUM_IR_VERSION, canonical, dim, make_layout, verify_lir


def typed(source):
    return check(source)


def _reseal(layout):
    return replace(layout, hash=blake3(canonical(layout)).hexdigest())


def test_canonical_identity_and_boolean_coordinate_order():
    layout = make_layout(typed("def id : Bool -> Bool = fun x: Bool. x"))
    renamed = make_layout(typed("def t : Bool -> Bool = fun y: Bool. y"))
    assert layout.hash == renamed.hash
    assert canonical(layout).startswith(RUM_IR_VERSION.to_bytes(4, "little"))
    assert [(o.tag, o.args) for o in layout.plan] == [
        ("Input", ()),
        ("Output", (0,)),
    ]
    for literal, index in (("true", 0), ("false", 1)):
        layout = make_layout(typed(f"def t : Bool = {literal}"))
        assert layout.buffers[0].entries == ((index, 1),)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda o: replace(o, slot=True), "bad slot"),
        (lambda o: replace(o, args=(1,)), "bad reference"),
        (lambda o: replace(o, shape=(1, 2)), "bad slot"),
        (lambda o: replace(o, spec="...i->...i"), "unexpected op metadata"),
    ],
)
def test_rehashed_bad_input_is_rejected(mutate, match):
    layout = make_layout(typed("def id : Bool -> Bool = fun x: Bool. x"))
    edited = replace(layout, plan=(mutate(layout.plan[0]), layout.plan[1]))
    with pytest.raises(RumError, match=match):
        verify_lir(_reseal(edited))


def test_rehashed_sparse_constant_rejects_boolean_indices_and_entries():
    layout = make_layout(typed("def truth : Bool = true"))
    for entries in (((False, 1),), ((0, True),), ((0, 1), (0, 1))):
        edited = replace(layout, buffers=(replace(layout.buffers[0], entries=entries),))
        with pytest.raises(RumError, match="bad sparse entries"):
            verify_lir(_reseal(edited))


def test_einsum_verifier_detects_bad_axis_and_duplicate_value_use():
    layout = make_layout(
        typed(
            "def app : (Bool -> Bool) -> Bool -> Bool = "
            "fun f: Bool -> Bool. fun x: Bool. f x"
        )
    )
    i, op = next((i, op) for i, op in enumerate(layout.plan) if op.tag == "Einsum")
    invalid = (
        replace(op, spec="...ij,...j->...z"),
        replace(op, args=(op.args[0], op.args[0])),
    )
    for bad in invalid:
        edited = replace(layout, plan=(*layout.plan[:i], bad, *layout.plan[i + 1 :]))
        with pytest.raises(RumError, match="einsum"):
            verify_lir(_reseal(edited))


def test_limits_and_hash_fail_with_distinct_diagnostics():
    program = typed("def truth : Bool = true")
    with pytest.raises(RumError, match="R0402"):
        make_layout(program, max_dense_elems=1)
    with pytest.raises(RumError, match="R0405"):
        make_layout(program, max_plan_ops=1)
    with pytest.raises(RumError, match="content hash mismatch"):
        verify_lir(replace(make_layout(program), hash="0" * 64))
    ty = BOOL
    for _ in range(62):
        ty = Type("Fun", BOOL, ty)
    assert dim(ty) == 1 << 63
    with pytest.raises(RumError, match="R0401"):
        dim(Type("Fun", BOOL, ty))
