"""Tests for the pinned oracle adapter boundary (not open-program oracles)."""

from dataclasses import replace

import pytest
import rumc
from oracle.authors import load, translate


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
