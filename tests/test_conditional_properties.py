"""Type-directed strict terms and independent multilinear/gradient oracles."""

import itertools

import pytest
import rumc
import torch
from hypothesis import given
from hypothesis import strategies as st
from oracle.authors import load, translate
from oracle.profiles import DIFFERENTIAL


@st.composite
def programs(draw, *, closed=False):
    """Build Bool terms by splitting an exact free linear context."""
    width = draw(st.integers(1, 3)) if not closed else 0
    names = tuple(f"x{i}" for i in range(width))
    fresh = itertools.count()

    def term(context, depth, require_if=False):
        if not require_if and (depth == 0 or draw(st.booleans())):
            if not context:
                return draw(st.sampled_from(("true", "false")))
            if len(context) == 1:
                return context[0]
            # Total ground constructor: strict false branch consumes its context.
            rest = term(context[1:], 0)
            return f"(if {context[0]} then {rest} else {rest})"
        left = tuple(x for x in context if draw(st.booleans()))
        right = tuple(x for x in context if x not in left)
        if require_if or draw(st.booleans()):
            pred = term(left, depth - 1)
            yes = term(right, depth - 1)
            no = term(right, depth - 1)
            return f"(if {pred} then {yes} else {no})"
        parameter = f"z{next(fresh)}"
        body = term((*left, parameter), depth - 1)
        arg = term(right, depth - 1)
        return f"((fun {parameter}:Bool.{body}) {arg})"

    body = term(names, draw(st.integers(1, 5)), True)
    domain = "Bool->" * width + "Bool"
    bind = "".join(f"fun {name}:Bool." for name in names)
    return f"def p:{domain}={bind}{body}", width


def _basis(bit):
    return torch.tensor([1.0, 0.0] if bit else [0.0, 1.0], dtype=torch.float64)


def _tables(source, width):
    ref = load()
    syntax, comp = ref.syntax, ref.compiling
    program = rumc.check(source)
    term = translate(program.root, syntax)
    model = rumc.compile(program, dtype=torch.float64)
    table = []
    for bits in itertools.product((True, False), repeat=width):
        external = comp.compile(term)({})
        current = term
        for bit in bits:
            external = external(
                comp.TypedTensor(_basis(bit).to(comp.device), syntax.TyBool())
            )
            current = syntax.TmApp(
                current, (syntax.TmTrue if bit else syntax.TmFalse)()
            )
        expected = ref.evaluating.evaluate(current, {})
        assert type(expected) in (syntax.VTrue, syntax.VFalse)
        bit = type(expected) is syntax.VTrue
        assert torch.equal(external.data.cpu(), _basis(bit))
        value = rumc.evaluate(
            program, [(rumc.VTrue if x else rumc.VFalse)() for x in bits]
        )
        assert value == (rumc.VTrue if bit else rumc.VFalse)()
        actual = model(*map(_basis, bits))
        assert actual.dtype == torch.float64 and torch.equal(actual, _basis(bit))
        table.append((bits, _basis(bit)))
    return model, table


@given(programs(closed=True), programs(closed=True))
@DIFFERENTIAL
def test_generated_closed_distinct(first, second):
    model_a, table_a = _tables(*first)
    model_b, table_b = _tables(*second)
    if not torch.equal(table_a[0][1], table_b[0][1]):
        assert not torch.equal(model_a(), model_b())


@given(programs())
@DIFFERENTIAL
def test_generated_conditional_properties(case):
    model, table = _tables(*case)
    points = tuple(
        torch.tensor(
            [0.1234567890123 + i / 13, 0.8765432109877 - i / 13],
            dtype=torch.float64,
            requires_grad=True,
        )
        for i in range(case[1])
    )

    def expectation(*args):
        out = torch.zeros(2, dtype=torch.float64)
        for bits, basis in table:
            weight = torch.ones((), dtype=torch.float64)
            for bit, arg in zip(bits, args, strict=True):
                weight = weight * arg[0 if bit else 1]
            out = out + weight * basis
        return out

    actual = model(*points)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expectation(*points), rtol=1e-12, atol=1e-12)
    for i, arg in enumerate(points):
        zeroed = (*points[:i], torch.zeros_like(arg), *points[i + 1 :])
        torch.testing.assert_close(
            model(*zeroed), torch.zeros_like(actual), rtol=0, atol=0
        )
        split = lambda replacement, i=i: (*points[:i], replacement, *points[i + 1 :])
        u = torch.tensor([-0.125, 0.726234342343], dtype=torch.float64)
        torch.testing.assert_close(
            model(*split(arg + u)),
            model(*split(arg)) + model(*split(u)),
            rtol=1e-12,
            atol=1e-12,
        )
    assert torch.autograd.gradcheck(model, points)
    assert torch.autograd.gradgradcheck(model, points)


@given(st.lists(st.booleans(), max_size=8), st.booleans())
@DIFFERENTIAL
def test_generated_invalid_contexts(wrappers, overlap):
    body = "if x then false else x" if overlap else "if b then x else y"
    for i, swap in enumerate(wrappers):
        t = f"(fun k{i}:Bool.k{i})"
        body = f"{t} ({body})" if swap else f"(if ({body}) then true else false)"
    prefix = (
        "Bool->Bool=fun x:Bool."
        if overlap
        else "Bool->Bool->Bool->Bool=fun b:Bool.fun x:Bool.fun y:Bool."
    )
    with pytest.raises(rumc.Diagnostic) as failure:
        rumc.check("def bad:" + prefix + body)
    assert failure.value.code == ("R0201" if overlap else "R0205")
