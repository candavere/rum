"""independent paired source/reference grammar for strict Nat."""

import re
from pathlib import Path

import pytest
import rumc
import torch
from hypothesis import given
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
    return source


def test_nat_evaluator_all_sizes():
    sampled = []

    @given(closed_nats())
    @DIFFERENTIAL
    def compare(case):
        source = _check(case)
        sampled.append(
            any(int(token) >= 10 for token in re.findall(r"\b\d+\b", source))
        )

    compare()
    assert sampled and 5 * sum(sampled) >= len(sampled), (
        f"Nat >=10 in only {sum(sampled)}/{len(sampled)} compared programs"
    )


@given(closed_nats(ceiling=9))
@DIFFERENTIAL
def test_nat_author_compiler_below_cutoff(case):
    _check(case, author_compiler=True)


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


def test_false_base_parity_through_600():
    source = (
        Path(__file__).resolve().parents[1] / "examples" / "parity.rum"
    ).read_text()
    checked = rumc.check(source)
    model = rumc.compile(checked, dtype=torch.float64)
    eye = torch.eye(601, dtype=torch.float64)
    output = model(eye)
    ref = load()
    s = ref.syntax
    basis = torch.eye(2, dtype=torch.float64)
    for k in range(601):
        term = s.TmIter(
            s.TmFalse(),
            "bit",
            s.TmIf(s.TmVar("bit"), s.TmFalse(), s.TmTrue()),
            _numeral(s, k),
        )
        actual = ref.evaluating.evaluate(term, {})
        assert type(actual) is (s.VTrue if k % 2 else s.VFalse)
        value = rumc.VTrue() if k % 2 else rumc.VFalse()
        expected = basis[1 - (k % 2)]
        assert rumc.evaluate(checked, [rumc.VNat(k)]) == value
        assert output.dtype == torch.float64 and torch.equal(output[k], expected)
        if 10 <= k <= 14:
            author_output = ref.compiling.compile(term)({}).data.cpu()
            assert torch.equal(author_output, torch.zeros_like(expected))
            assert not torch.equal(author_output, expected)


def test_all_distinct_naturals_after_padding():
    rows = []
    for n in range(601):
        vector, value = _rum(str(n))
        assert value == rumc.VNat(n)
        assert 0 < vector.numel() <= 601
        rows.append(torch.nn.functional.pad(vector, (0, 601 - vector.numel())))
    assert torch.equal(torch.stack(rows), torch.eye(601, dtype=torch.float64))

    ref = load()
    a, b = (
        ref.compiling.compile(_numeral(ref.syntax, n))({}).data.cpu() for n in (10, 11)
    )
    assert torch.equal(a, b) and torch.count_nonzero(a).item() == 0
    assert not torch.equal(rows[10], rows[11])


def test_iter_captured_outer_rejected_before_unused_binder():
    with pytest.raises(rumc.Diagnostic) as failure:
        rumc.check("def f:Nat->Nat=fun b:Nat.iter 0{zero=>1;succ y=>b}")
    assert failure.value.code == "R0208"
