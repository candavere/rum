"""Cross-check strict closed and open terms against pinned external code."""

import itertools

import pytest
import rumc
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from oracle.authors import load, translate


@st.composite
def wrappers(draw):
    return draw(st.lists(st.booleans(), max_size=8))


def wrap(expr, flags):
    # Two beta-redex shapes, preserving a single free occurrence when open.
    for i, flag in enumerate(flags):
        if flag:
            expr = f"(fun x{i}:Bool. x{i}) ({expr})"
        else:
            expr = f"(fun f{i}:Bool->Bool. f{i} ({expr})) (fun q{i}:Bool. q{i})"
    return expr


def reference_bit(value, syntax):
    if type(value) is syntax.VTrue:
        return True
    if type(value) is syntax.VFalse:
        return False
    raise AssertionError(f"External oracle did not return Bool: {value!r}")


def basis(bit):
    return torch.tensor([1.0, 0.0] if bit else [0.0, 1.0], dtype=torch.float64)


@given(wrappers(), st.booleans())
@settings(max_examples=200, derandomize=True, database=None, deadline=None)
def test_author_closed(flags, bit):
    ref = load()
    expression = wrap("true" if bit else "false", flags)
    typed = rumc.check(f"def program:Bool={expression}")
    term = translate(typed.root, ref.syntax)
    expected = reference_bit(ref.evaluating.evaluate(term, {}), ref.syntax)
    assert expected is bit
    assert type(rumc.evaluate(typed)) is (rumc.VTrue if expected else rumc.VFalse)
    assert torch.equal(ref.compiling.compile(term)({}).data.cpu(), basis(expected))
    assert torch.equal(rumc.compile(typed, dtype=torch.float64)(), basis(expected))


@pytest.mark.parametrize("bits", tuple(itertools.product((False, True), repeat=2)))
@given(wrappers())
@settings(max_examples=50, derandomize=True, database=None, deadline=None)
def test_author_open(bits, flags):
    ref = load()
    expression = wrap("k x", flags)
    typed = rumc.check(
        f"def program:(Bool->Bool)->Bool->Bool=fun k:Bool->Bool. fun x:Bool. {expression}"
    )
    term = translate(typed.root, ref.syntax)
    for bit in (False, True):
        # Independently compare representable strict identity at evaluator level.
        # For every basis matrix, compare the two open compilers (including
        # non-denotable basis matrices).
        m = torch.zeros((2, 2), dtype=torch.float64)
        m[int(bits[0]), int(bits[1])] = 1.0
        s, c = ref.syntax, ref.compiling
        external_type = s.TyFun(s.TyBool(), s.TyBool())
        external_m = c.TypedTensor(m.to(c.device), external_type)
        external_bit = c.TypedTensor(basis(bit).to(c.device), s.TyBool())
        expected = c.compile(term)({})(external_m)(external_bit).data.cpu()
        compiled = rumc.compile(typed, dtype=torch.float64)
        assert torch.equal(compiled(m, basis(bit)), expected)
        open_application = s.TmApp(
            s.TmApp(term, s.TmFun("z", s.TyBool(), s.TmVar("z"))),
            (s.TmTrue if bit else s.TmFalse)(),
        )
        actual = reference_bit(ref.evaluating.evaluate(open_application, {}), s)
        p = rumc.check("def identity:Bool->Bool=fun z:Bool. z")
        assert actual is bit
        assert type(
            rumc.evaluate(
                typed, [rumc.evaluate(p), rumc.VTrue() if bit else rumc.VFalse()]
            )
        ) is (rumc.VTrue if actual else rumc.VFalse)
