"""Strict Boolean/function bridge to the pinned external oracle."""

import importlib
import json
from functools import cache
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

PIN = "8f1fad9f11646fb86ed48349d1ee631eb43ceb15"
URL = "https://github.com/joeyginorio/compiling-to-recurrent-neurons"


@cache
def load():
    matching = []
    for dist in metadata.distributions():
        record = dist.read_text("direct_url.json")
        if record:
            provenance = json.loads(record)
            if (
                provenance.get("url", "").removesuffix(".git") == URL
                and provenance.get("vcs_info", {}).get("commit_id") == PIN
            ):
                matching.append(dist)
    if len(matching) != 1:
        raise RuntimeError(f"Install exactly one external oracle at {URL}@{PIN}")
    dist = matching[0]
    modules = (dist.read_text("top_level.txt") or "").split()
    if len(modules) != 1 or not modules[0].isidentifier():
        raise RuntimeError("Missing or ambiguous top_level.txt for the pinned oracle")
    name = modules[0]
    result = {}
    for part in ("syntax", "evaluating", "compiling"):
        relative = f"{name}/{part}.py"
        if relative not in {str(path) for path in (dist.files or ())}:
            raise RuntimeError(f"Missing installed reference module {part}")
        module = importlib.import_module(f"{name}.{part}")
        if Path(module.__file__).resolve() != dist.locate_file(relative).resolve():
            raise RuntimeError(f"Unexpected reference module location: {part}")
        result[part] = module
    return SimpleNamespace(**result)


def _type(ty, syntax):
    if ty.kind == "Bool":
        return syntax.TyBool()
    if ty.kind == "Fun" and ty.arg is not None and ty.result is not None:
        return syntax.TyFun(_type(ty.arg, syntax), _type(ty.result, syntax))
    raise ValueError(f"Unsupported oracle type: {ty!r}")


def translate(node, syntax):
    """Only consume checked strict TIR, never Vec, iter, extern or elaborated terms."""
    children = node.children
    match node.kind:
        case "Var" if not children and node.name is not None:
            term = syntax.TmVar(node.name)
        case "True" if not children:
            term = syntax.TmTrue()
        case "False" if not children:
            term = syntax.TmFalse()
        case "Fun" if (
            len(children) == 1 and node.name is not None and node.ty.arg is not None
        ):
            term = syntax.TmFun(
                node.name, _type(node.ty.arg, syntax), translate(children[0], syntax)
            )
        case "If" if len(children) == 3:
            pred, yes, no = children
            if (
                pred.ty.kind != "Bool"
                or yes.ty != no.ty
                or yes.ty != node.ty
                or yes.ctx != no.ctx
                or not set(pred.ctx).isdisjoint(yes.ctx)
                or set(node.ctx) != {*pred.ctx, *yes.ctx}
            ):
                raise ValueError("Expected a checked, strictly linear If")
            term = syntax.TmIf(*(translate(child, syntax) for child in children))
        case "App" if len(children) == 2:
            term = syntax.TmApp(*(translate(child, syntax) for child in children))
        case _:
            raise ValueError(f"Unsupported oracle term: {node.kind!r}")
    term.ty_checked = _type(node.ty, syntax)
    return term
