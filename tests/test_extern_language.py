"""External names live outside the linear variable context."""

import subprocess
import sys
from dataclasses import replace

import pytest
import rumc
from rumc.__main__ import main

DECL = "extern h:Bool->Bool "
SUCC = "def f: Nat -> Bool = fun n:Nat. iter n {zero=>true;succ x=>h x}"


def test_round_trip_and_independent_interpreter():
    src = "# π\n" + DECL + "extern g:Bool->Bool def f:Bool=h (g (h false))"
    parsed = rumc.parse(src, filename="in.rum")
    program = rumc.check(parsed)
    assert program.externs == (
        rumc.HoleSpec("h", rumc.BOOL, rumc.BOOL),
        rumc.HoleSpec("g", rumc.BOOL, rumc.BOOL),
    )
    seen = []

    def record(name):
        def run(arg):
            seen.append(name)
            return arg

        return run

    for variant in (program, rumc.normalize(program)):
        assert rumc.parse(rumc.pretty(variant)) == parsed
        seen.clear()
        assert (
            rumc.evaluate(variant, holes={"h": record("h"), "g": record("g")})
            == rumc.VFalse()
        )
        assert seen == ["h", "g", "h"]
    assert rumc.parse(rumc.pretty(parsed)) == parsed
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys, rumc
p = rumc.check({(DECL + SUCC)!r})
assert rumc.evaluate(p, [rumc.VNat(601)], holes={{"h":lambda v:v}}) == rumc.VTrue()
assert "torch" not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "source,code",
    [
        (DECL + "def t:Bool=true", "R0103"),
        ("def f:Bool->Bool=fun h:Bool.h", "R0104"),
        ("def f:Bool=iter 3 {zero=>true;succ h=>h}", "R0104"),
        ("def t:Bool=h 5", "R0203"),
        ("def t:Bool->Bool=fun z:Bool. h true", "R0202"),
        ("def t:Bool->Bool=fun z:Bool. if h z then z else z", "R0201"),
        ("def t:Bool->Bool=fun z:Bool. iter 3 {zero=>true;succ y=>h z}", "R0208"),
    ],
)
def test_extern_errors(source, code):
    text = "# α\n" + DECL + source
    with pytest.raises(rumc.Diagnostic) as err:
        rumc.check(text)
    diagnostic = err.value
    assert diagnostic.code == code and diagnostic.hint
    if code in ("R0103", "R0104"):
        (before,) = diagnostic.related
        assert before.end < diagnostic.span.start
        for spot in (before, diagnostic.span):
            assert text.encode()[spot.start : spot.end] == b"h"


def test_extern_declarations_are_function_maps():
    with pytest.raises(rumc.Diagnostic, match="R0203"):
        rumc.check("extern h:Bool def f:Bool=h")


def test_invalid_extern_tir_fails_independent_check():
    p = rumc.check(DECL + "def f:Bool->Bool=h")
    for bad in (
        replace(p, externs=()),
        replace(p, externs=p.externs * 2),
        replace(p, root=replace(p.root, binder=0)),
        replace(p, root=replace(p.root, name="g")),
        replace(p, externs=(rumc.HoleSpec("h", rumc.NAT, rumc.BOOL),)),
    ):
        with pytest.raises(rumc.IrViolation):
            rumc.verify_tir(bad)


def test_interpreter_captures_own_bindings():
    yes = rumc.VTrue()
    no = rumc.VFalse()
    p = rumc.check(DECL + "def f: Bool -> Bool = h")
    negate = rumc.evaluate(p, holes={"h": lambda x: no if x == yes else yes})
    other = rumc.check(DECL + "def a:(Bool->Bool)->Bool=fun z:Bool->Bool. h (z true)")
    assert rumc.evaluate(other, [negate], holes={"h": lambda x: x}) == no
    with pytest.raises(ValueError, match="missing holes"):
        rumc.evaluate(p)
    with pytest.raises(ValueError, match="extra holes"):
        rumc.evaluate(p, holes={"h": lambda x: x, "extra": lambda x: x})
    with pytest.raises(TypeError, match="extern h"):
        rumc.evaluate(p, [no], holes={"h": lambda x: rumc.VNat(1)})


def test_multilinear_argument_reachability():
    assert rumc.multilinear_slots(rumc.check(DECL + "def f:Bool->Bool=h")) == ()
    assert rumc.multilinear_slots(
        rumc.check(DECL + "def f:Bool->Bool=fun a:Bool.a")
    ) == (0,)
    assert rumc.multilinear_slots(rumc.check("def f:Bool->Bool=fun a:Bool.a")) == (0,)
    prefix = DECL + "def f:Bool->Bool->Bool=fun b:Bool. "
    for expr, expected in (
        ("if b then h else fun y:Bool.y", (0,)),
        ("fun x:Bool. h (if b then x else x)", ()),
        ("fun x:Bool. if h b then x else x", (1,)),
        ("fun x:Bool. (fun f:Bool->Bool. if b then f x else f x) h", (0,)),
        ("fun x:Bool. if b then h x else x", (0,)),
    ):
        p = rumc.check(prefix + expr)
        assert rumc.multilinear_slots(p) == expected
        assert rumc.multilinear_slots(rumc.normalize(p)) == expected
    nested = (
        DECL
        + """def f:Nat->Bool->Bool=fun n:Nat. fun x:Bool.
         iter n {zero=>x;succ y=>iter 3 {zero=>y;succ z=>h z}}"""
    )
    assert rumc.multilinear_slots(rumc.check(nested)) == (0,)


def test_cli_extern_check_format_lir_and_unbound_run(tmp_path, capsys):
    path = tmp_path / "map.rum"
    path.write_text(DECL + SUCC)
    assert main(["check", str(path)]) == 0
    assert capsys.readouterr().out.strip() == "f: Nat -> Bool"
    assert main(["format", str(path)]) == 0
    assert rumc.parse(capsys.readouterr().out) == rumc.parse(path.read_text())
    assert main(["lir", str(path)]) == 0
    layout = capsys.readouterr().out
    assert "Hole(" in layout and "extern h : Bool -> Bool" in layout
    assert main(["run", str(path), "2"]) == 1
    message = capsys.readouterr().err
    assert "R0704" in message and "h" in message
