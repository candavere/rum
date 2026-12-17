"""Differential checks on the strict common fragment: no Vec, externs or iter."""

import itertools
from dataclasses import replace

import pytest
import rumc
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from oracle.authors import load, translate
from rumc.normalize import normalize


def test_reference_scope():
    ref = load()
    v = rumc.check("def v:Vec[2]->Vec[2] = fun x:Vec[2].x")
    with pytest.raises(ValueError, match="Unsupported oracle type"):
        translate(v.root, ref.syntax)
    n = rumc.check("def t:Bool=if true then false else true").root
    with pytest.raises(ValueError, match="Unsupported oracle term"):
        translate(replace(n, kind="Iter"), ref.syntax)
    b, x, y = n.children
    with pytest.raises(ValueError, match="strictly linear"):
        translate(replace(n, children=(b, replace(x, ctx=(1,)), y)), ref.syntax)


@st.composite
def conditionals(draw):
    # Choose either a strict split of (selector, payload) or applying
    # a conditional of two closed functions to the payload. Leaves are
    # unary truth tables that each consume the parameter exactly once.
    def table(var):
        yes, no = draw(st.tuples(st.booleans(), st.booleans()))
        return f"(if {var} then {str(yes).lower()} else {str(no).lower()})"

    head = draw(st.sampled_from(["b", "(if b then false else true)"]))
    if draw(st.booleans()):
        body = f"if {head} then {table('x')} else {table('x')}"
    else:
        body = f"(if {head} then (fun z:Bool.{table('z')}) else (fun y:Bool.{table('y')})) x"
    return "fun b:Bool. fun x:Bool." + body


def _reference(function, bits):
    ref = load()
    c, s = ref.compiling, ref.syntax
    p = rumc.check("def t:Bool->Bool->Bool=" + function)
    term = translate(p.root, s)
    expr = term
    out = c.compile(term)({})
    args = []
    values = []
    for bit in bits:
        expr = s.TmApp(expr, (s.TmTrue if bit else s.TmFalse)())
        arg = torch.tensor([1.0, 0.0] if bit else [0.0, 1.0], dtype=torch.float64)
        args.append(arg)
        values.append((rumc.VTrue if bit else rumc.VFalse)())
        out = out(c.TypedTensor(arg.to(c.device), s.TyBool()))
    actual = ref.evaluating.evaluate(expr, {})
    assert type(actual) in (s.VTrue, s.VFalse)
    expected = type(actual) is s.VTrue
    value = rumc.VTrue() if expected else rumc.VFalse()
    basis = torch.tensor([1.0, 0.0] if expected else [0.0, 1.0], dtype=torch.float64)
    assert torch.equal(out.data.cpu(), basis)
    assert rumc.evaluate(p, values) == value
    assert rumc.evaluate(normalize(p, max_dense_elems=2), values) == value
    return p, args, basis


@given(conditionals())
@settings(max_examples=64, derandomize=True, deadline=None, database=None)
def test_reference_conditional_programs(function):
    for bits in itertools.product((True, False), repeat=2):
        _reference(function, bits)


@given(conditionals())
@settings(max_examples=64, derandomize=True, deadline=None, database=None)
def test_compiler_conditional_programs(function):
    for bits in itertools.product((True, False), repeat=2):
        p, args, basis = _reference(function, bits)
        assert torch.equal(rumc.compile(p, dtype=torch.float64)(*args), basis)
        closed = rumc.check(
            f"def c:Bool=({function}) {str(bits[0]).lower()} {str(bits[1]).lower()}"
        )
        ref = load()
        term = translate(closed.root, ref.syntax)
        assert torch.equal(ref.compiling.compile(term)({}).data.cpu(), basis)
        assert torch.equal(rumc.compile(closed, dtype=torch.float64)(), basis)
