"""independent paired source/reference grammar for strict Nat."""

import re

import pytest
import rumc
import torch
from hypothesis import Phase, given, seed, settings
from hypothesis import strategies as st
from oracle.authors import load
from oracle.profiles import DIFFERENTIAL

# Keep the deep tail independently reachable; use an explicit numeric ceiling
# for the *entire* author compiler input, including intermediates.
COUNTS = st.one_of(st.integers(0, 3), st.integers(8, 13), st.integers(10, 600))


def _numeral(s, n):
    term = s.TmZero()
    for _ in range(n):
        term = s.TmSucc(term)
    return term


def _nat(s, value):
    n = 0
    while type(value) is s.VSucc:
        n += 1
        value = value.v
    assert type(value) is s.VZero
    return n


@st.composite
def closed_nats(draw, ceiling=600):
    n = draw(COUNTS if ceiling == 600 else st.integers(0, ceiling))
    shape = draw(st.sampled_from(("literal", "succ", "if", "iter")))
    flag = draw(st.booleans())
    other = draw(st.integers(0, ceiling))
    return n, shape, flag, other


def _pair(case, s):
    n, shape, flag, other = case
    if shape == "succ" and n:
        return f"succ {n - 1}", s.TmSucc(_numeral(s, n - 1))
    if shape == "if":
        text = str(flag).lower()
        return (
            f"if {text} then {n} else {other}",
            s.TmIf(
                (s.TmTrue if flag else s.TmFalse)(), _numeral(s, n), _numeral(s, other)
            ),
        )
    if shape == "iter":
        return (
            f"iter {n} {{ zero => zero ; succ y => succ y }}",
            s.TmIter(s.TmZero(), "y", s.TmSucc(s.TmVar("y")), _numeral(s, n)),
        )
    return str(n), _numeral(s, n)


def _rum(source):
    p = rumc.check(f"def n:Nat={source}")
    model = rumc.compile(p, dtype=torch.float64)
    vector = model()
    assert vector.dtype == torch.float64
    value = rumc.evaluate(p)
    assert rumc.decode(vector, p.ty) == value
    return vector, value


def _check(case, *, author_compiler=False):
    ref = load()
    source, term = _pair(case, ref.syntax)
    n = _nat(ref.syntax, ref.evaluating.evaluate(term, {}))
    vector, value = _rum(source)
    assert value == rumc.VNat(n)
    basis = torch.zeros_like(vector)
    assert n < vector.numel()
    basis[n] = 1
    assert torch.equal(vector, basis)
    if author_compiler:
        result = ref.compiling.compile(term)({}).data.cpu()
        expected = torch.zeros_like(result)
        expected[n] = 1
        assert torch.equal(result, expected)


@given(closed_nats())
@DIFFERENTIAL
def test_nat_evaluator_all_sizes(case):
    _check(case)


@given(closed_nats(ceiling=9))
@DIFFERENTIAL
def test_nat_author_compiler_below_cutoff(case):
    _check(case, author_compiler=True)


def test_nat_literal_coverage():
    sampled = []

    @seed(50737)
    @settings(max_examples=200, database=None, phases=(Phase.generate,), deadline=None)
    @given(closed_nats())
    def sample(case):
        source, _ = _pair(case, load().syntax)
        sampled.append(
            any(int(token) >= 10 for token in re.findall(r"\b\d+\b", source))
        )

    sample()
    assert len(sampled) == 200
    assert sum(sampled) >= 40, f"Nat >=10 in only {sum(sampled)}/200 sources"


@pytest.mark.parametrize("n", (9, 10, 11, 600))
def test_documented_author_truncation(n):
    ref = load()
    term = _numeral(ref.syntax, n)
    assert _nat(ref.syntax, ref.evaluating.evaluate(term, {})) == n
    result = ref.compiling.compile(term)({}).data.cpu()
    assert result.numel() == 10
    if n == 9:
        assert result.nonzero().flatten().tolist() == [9]
        assert result[9].item() == 1
    else:
        assert torch.count_nonzero(result).item() == 0
    _check((n, "literal", True, 0))


@given(COUNTS, st.booleans())
@DIFFERENTIAL
def test_nat_open_basis(n, iterate):
    ref = load()
    s = ref.syntax
    body = "iter x { zero => zero ; succ y => succ y }" if iterate else "succ x"
    external_body = (
        s.TmIter(s.TmZero(), "y", s.TmSucc(s.TmVar("y")), s.TmVar("x"))
        if iterate
        else s.TmSucc(s.TmVar("x"))
    )
    term = s.TmFun("x", s.TyNat(), external_body)
    applied = s.TmApp(term, _numeral(s, n))
    expected = _nat(s, ref.evaluating.evaluate(applied, {}))
    p = rumc.check(f"def f:Nat->Nat=fun x:Nat.{body}")
    arg = rumc.VNat(n)
    vector = rumc.encode(arg, p.ty.arg, device="cpu", dtype=torch.float64)
    result = rumc.compile(p, dtype=torch.float64)(vector)
    assert result.dtype == vector.dtype
    assert (
        rumc.decode(result, p.ty.result)
        == rumc.evaluate(p, [arg])
        == rumc.VNat(expected)
    )


@given(st.integers(0, 600), st.integers(1, 600))
@DIFFERENTIAL
def test_generated_distinct_nats(n, displacement):
    m = (n + displacement) % 601
    assert n != m
    a, va = _rum(str(n))
    b, vb = _rum(str(m))
    assert va != vb
    # Compare after padding: different raw lengths alone are not proof.
    length = max(a.numel(), b.numel())
    a = torch.nn.functional.pad(a, (0, length - a.numel()))
    b = torch.nn.functional.pad(b, (0, length - b.numel()))
    assert not torch.equal(a, b)
