"""Spanned source, lexical resolution, linear checking and independent TIR validation."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from .errors import RumError


@dataclass(frozen=True, slots=True)
class Span:
    """Offsets are UTF-8 bytes; end is exclusive."""

    filename: str
    start: int
    end: int


class Diagnostic(RumError):
    """Source problem, with a primary range and optional related ranges."""


class IrViolation(RumError):
    def __init__(self, node: Node, message: str):
        super().__init__(
            "IE0001",
            f"node {node.id}: {message}",
            node.span,
            "Check compiler annotations and binder resolution.",
        )


@dataclass(frozen=True, slots=True, eq=False)
class Type:
    kind: str
    arg: Type | None = None
    result: Type | None = None
    size: int | None = None
    _hash: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind == "Vec":
            if (
                type(self.size) is not int
                or not 0 <= self.size < 2**32
                or self.arg is not None
                or self.result is not None
            ):
                raise ValueError("Vec needs a u32 dimension")
        elif self.size is not None:
            raise ValueError("Only Vec takes a size")
        elif self.kind == "Fun":
            if not isinstance(self.arg, Type) or not isinstance(self.result, Type):
                raise ValueError("Fun needs a domain and a codomain")
        elif self.kind != "Bool" or self.arg is not None or self.result is not None:
            raise ValueError("expected Bool, Vec or Fun")
        object.__setattr__(
            self, "_hash", hash((self.kind, self.arg, self.result, self.size))
        )

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Type):
            return NotImplemented
        work: list[tuple[Type, Type]] = [(self, other)]
        while work:
            left, right = work.pop()
            if left is right:
                continue
            if (
                left.kind != right.kind
                or left.size != right.size
                or hash(left) != hash(right)
            ):
                return False
            if left.arg and left.result and right.arg and right.result:
                work.extend(((left.arg, right.arg), (left.result, right.result)))
        return True

    def __str__(self) -> str:
        out: list[str] = []
        work: list[Type | str] = [self]
        while work:
            item = work.pop()
            if isinstance(item, str):
                out.append(item)
            elif item.arg and item.result:
                work.extend((item.result, " -> "))
                if item.arg.kind == "Fun":
                    work.extend((")", item.arg, "("))
                else:
                    work.append(item.arg)
            else:
                out.append("Bool" if item.size is None else f"Vec[{item.size}]")
        return "".join(out)


BOOL = Type("Bool")


@dataclass(frozen=True, slots=True)
class _Token:
    value: str
    span: Span


@dataclass(frozen=True, slots=True, eq=False)
class Expr:
    kind: str
    span: Span = field(compare=False)
    name: str | None = None
    param: Type | None = None
    children: tuple[Expr, ...] = ()
    name_span: Span | None = field(default=None, compare=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expr):
            return NotImplemented
        work: list[tuple[Expr, Expr]] = [(self, other)]
        while work:
            a, b = work.pop()
            if a is b:
                continue
            if (a.kind, a.name, a.param, len(a.children)) != (
                b.kind,
                b.name,
                b.param,
                len(b.children),
            ):
                return False
            work.extend(zip(a.children, b.children, strict=True))
        return True


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    ty: Type
    root: Expr
    source: str = field(compare=False)
    filename: str = field(compare=False)
    span: Span = field(compare=False)
    type_span: Span = field(compare=False)


@dataclass(frozen=True, slots=True)
class Node:
    id: int
    kind: str
    ty: Type
    ctx: tuple[int, ...]
    span: Span
    binder: int | None = None
    name: str | None = None
    children: tuple[Node, ...] = ()


@dataclass(frozen=True, slots=True)
class TypedProgram:
    name: str
    ty: Type
    root: Node
    source: str
    filename: str
    types: tuple[Type, ...]
    contexts: tuple[tuple[int, ...], ...]
    shared: frozenset[int] = frozenset()


_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_WORDS = frozenset(
    [
        "def",
        "extern",
        "Bool",
        "Nat",
        "Vec",
        "fun",
        "if",
        "then",
        "else",
        "true",
        "false",
        "zero",
        "succ",
        "iter",
    ]
)
_LEX = re.compile(r"\s+|#[^\r\n]*|->|=>|[a-zA-Z_][a-zA-Z_0-9]*|[0-9][a-zA-Z_0-9]*|.")


def _tokens(source: str, filename: str) -> Iterator[_Token]:
    offset = 0
    for match in _LEX.finditer(source):
        word = match.group()
        try:
            end = offset + len(word.encode("utf-8"))
        except UnicodeEncodeError:
            raise Diagnostic(
                "R0001",
                "invalid Unicode source",
                Span(filename, offset, offset),
                "Use UTF-8 text.",
            ) from None
        span = Span(filename, offset, end)
        offset = end
        if word.isspace() or word.startswith("#"):
            continue
        if word[0] in "0123456789":
            if not word.isdecimal():
                raise Diagnostic(
                    "R0004", "malformed numeral", span, "Use decimal digits only."
                )
            digits = word.lstrip("0")
            if (len(digits), digits) > (10, "4294967295"):
                raise Diagnostic(
                    "R0003", "numeral above u32", span, "Use at most 4294967295."
                )
        yield _Token(word, span)
    yield _Token("", Span(filename, offset, offset))


def _identifier(word: str) -> bool:
    return word not in _WORDS and _IDENT.fullmatch(word) is not None


class _Parser:
    def __init__(self, source: str, filename: str):
        self.tokens = _tokens(source, filename)
        self.token = next(self.tokens)
        self.last = self.token
        self.filename = filename

    def expected(self, what: str) -> Diagnostic:
        text = self.token.value
        found = repr(text) if text else "end of input"
        return Diagnostic(
            "R0001" if text else "R0002",
            f"expected {what}, found {found}",
            self.token.span,
            f"Supply {what} here.",
        )

    def take(self, word: str) -> _Token:
        if not (
            _identifier(self.token.value)
            if word == "identifier"
            else word == self.token.value
        ):
            raise self.expected(word)
        self.last = self.token
        self.token = next(self.tokens)
        return self.last

    def span(self, start: int) -> Span:
        return Span(self.filename, start, self.last.span.end)

    def type_expr(self) -> Type:
        # Each group is a right-associated arrow chain.
        groups: list[list[Type]] = [[]]
        while True:
            if self.token.value == "(":
                self.take("(")
                groups.append([])
                continue
            if self.token.value == "Vec":
                self.take("Vec")
                self.take("[")
                numeral = self.token.value
                if not numeral.isdecimal():
                    raise self.expected("a vector dimension")
                self.take(numeral)
                self.take("]")
                groups[-1].append(Type("Vec", size=int(numeral.lstrip("0") or "0")))
            else:
                self.take("Bool")
                groups[-1].append(BOOL)
            while self.token.value != "->":
                chain = groups.pop()
                result = chain.pop()
                while chain:
                    result = Type("Fun", chain.pop(), result)
                if not groups:
                    return result
                self.take(")")
                groups[-1].append(result)
            self.take("->")

    def term(self) -> Expr:
        # A stack replaces recursive descent, including for deeply grouped source.
        tasks: list[tuple[str, int, _Token | None, Type | None]] = [
            ("term", 0, None, None)
        ]
        values: list[Expr] = []
        while tasks:
            action, start, binder, param = tasks.pop()
            token = self.token
            word = token.value
            if action == "term" and word == "if":
                self.take("if")
                tasks.extend(
                    (
                        ("conditional", token.span.start, None, None),
                        ("term", 0, None, None),
                        ("else", 0, None, None),
                        ("term", 0, None, None),
                        ("then", 0, None, None),
                        ("term", 0, None, None),
                    )
                )
            elif action in ("then", "else"):
                self.take(action)
            elif action == "conditional":
                no, yes, pred = values.pop(), values.pop(), values.pop()
                values.append(Expr("If", self.span(start), children=(pred, yes, no)))
            elif action == "term" and word == "fun":
                self.take("fun")
                name = self.take("identifier")
                self.take(":")
                ty = self.type_expr()
                self.take(".")
                tasks.extend(
                    (("wrap", token.span.start, name, ty), ("term", 0, None, None))
                )
            elif action == "wrap" and binder:
                body = values.pop()
                values.append(
                    Expr(
                        "Fun",
                        self.span(start),
                        binder.value,
                        param,
                        (body,),
                        binder.span,
                    )
                )
            elif action == "group":
                self.take(")")
                values[-1] = replace(values[-1], span=self.span(start))
            elif action == "join":
                arg, fn = values.pop(), values.pop()
                values.append(Expr("App", self.span(start), children=(fn, arg)))
            elif action == "more":
                if _identifier(word) or word in ("(", "true", "false"):
                    tasks.extend(
                        (
                            ("more", start, None, None),
                            ("join", start, None, None),
                            ("arg", 0, None, None),
                        )
                    )
            else:
                if action == "term":
                    tasks.append(("more", token.span.start, None, None))
                if word == "(":
                    self.take("(")
                    tasks.extend(
                        (
                            ("group", token.span.start, None, None),
                            ("term", 0, None, None),
                        )
                    )
                elif word in ("true", "false"):
                    self.take(word)
                    values.append(Expr(word.title(), token.span))
                elif _identifier(word):
                    self.take("identifier")
                    values.append(Expr("Var", token.span, word, name_span=token.span))
                else:
                    raise self.expected(
                        "a Boolean literal, variable, function or grouped expression"
                    )
        return values[0]


def parse(source: str, *, filename: str = "<input>") -> Program:
    p = _Parser(source, filename)
    start = p.take("def").span.start
    name = p.take("identifier").value
    p.take(":")
    type_start = p.token.span.start
    ty = p.type_expr()
    type_span = p.span(type_start)
    p.take("=")
    root = p.term()
    if p.token.value:
        raise p.expected("end of input")
    return Program(name, ty, root, source, filename, p.span(start), type_span)


def pretty(program: Program | TypedProgram) -> str:
    out = [f"def {program.name} : {program.ty} = "]
    stack: list[Expr | Node | str] = [program.root]
    while stack:
        term = stack.pop()
        if isinstance(term, str):
            out.append(term)
        elif term.kind == "Fun":
            arg = term.param if isinstance(term, Expr) else term.ty.arg
            out.append(f"fun {term.name}: {arg}. ")
            stack.append(term.children[0])
        elif term.kind == "If":
            pred, yes, no = term.children
            stack.extend((no, " else ", yes, " then ", pred, "if "))
        elif term.kind == "App":
            fn, arg_expr = term.children
            stack.extend((")", arg_expr, ") (", fn, "("))
        else:
            out.append(term.name or term.kind.lower())
    return "".join(out)


@dataclass(frozen=True, slots=True)
class _Binding:
    id: int
    ty: Type
    span: Span


def _resolve(root: Expr) -> list[tuple[Expr, _Binding | None]]:
    """Resolve lexical references first; return a postorder stream for typing."""
    scope: dict[str, _Binding] = {}
    order: list[tuple[Expr, _Binding | None]] = []
    stack = [(root, False)]
    fresh = 0
    while stack:
        expr, exiting = stack.pop()
        name = expr.name or ""
        site = expr.name_span or expr.span
        if exiting:
            order.append(
                (expr, scope.pop(name) if expr.kind == "Fun" else scope.get(name))
            )
            continue
        if expr.kind == "Fun":
            if name in scope:
                raise Diagnostic(
                    "R0102",
                    f"shadowed binder {name}",
                    site,
                    "Rename the inner binder and its uses.",
                    related=(scope[name].span,),
                )
            if expr.param is None:
                raise Diagnostic(
                    "R0002", "missing parameter type", site, "Add a type annotation."
                )
            scope[name] = _Binding(fresh, expr.param, site)
            fresh += 1
        elif expr.kind == "Var" and name not in scope:
            raise Diagnostic(
                "R0101",
                f"unbound name {name}",
                site,
                "Use the name of an enclosing parameter.",
            )
        stack.append((expr, True))
        stack.extend((child, False) for child in reversed(expr.children))
    return order


def _mismatch(expected: Type, found: Type, span: Span, other: Span) -> Diagnostic:
    return Diagnostic(
        "R0203",
        f"expected {expected}, found {found}",
        span,
        "Match the expression to the declared type.",
        related=(other,),
    )


def check(program: Program | str) -> TypedProgram:
    p = parse(program) if isinstance(program, str) else program
    types: dict[Type, Type] = {}
    contexts: dict[tuple[int, ...], tuple[int, ...]] = {}
    built: list[tuple[Node, dict[int, Span]]] = []
    names: dict[int, str] = {}
    for index, (expr, binding) in enumerate(_resolve(p.root)):
        uses: dict[int, Span] = {}
        children: tuple[Node, ...] = ()
        if expr.kind in ("True", "False"):
            ty = BOOL
        elif expr.kind == "Var" and binding:
            ty = binding.ty
            names[binding.id] = expr.name or ""
            uses[binding.id] = expr.name_span or expr.span
        elif expr.kind == "Fun" and binding:
            body, uses = built.pop()
            if binding.id not in uses:
                raise Diagnostic(
                    "R0202",
                    f"unused variable {expr.name}",
                    binding.span,
                    f"Use {expr.name} exactly once in the body, or remove the binder.",
                )
            del uses[binding.id]
            ty = Type("Fun", binding.ty, body.ty)
            children = (body,)
        elif expr.kind == "App":
            arg, other = built.pop()
            fn, uses = built.pop()
            duplicates = uses.keys() & other.keys()
            if duplicates:
                key = min(duplicates, key=lambda k: other[k].start)
                raise Diagnostic(
                    "R0201",
                    "variable used twice",
                    other[key],
                    "rum is linear: each variable is used once. "
                    "Use it in one place, or in both branches of an if.",
                    related=(uses[key],),
                )
            if fn.ty.arg is None or fn.ty.result is None:
                raise Diagnostic(
                    "R0204",
                    f"cannot apply {fn.ty}",
                    fn.span,
                    "Put a function to the left of the argument.",
                )
            if fn.ty.arg != arg.ty:
                raise _mismatch(fn.ty.arg, arg.ty, arg.span, fn.span)
            ty = fn.ty.result
            uses.update(other)
            children = (fn, arg)
        elif expr.kind == "If":
            no, right = built.pop()
            yes, left = built.pop()
            pred, uses = built.pop()
            if pred.ty != BOOL:
                raise Diagnostic(
                    "R0206",
                    f"expected Bool condition, found {pred.ty}",
                    pred.span,
                    "Use a Bool selector.",
                )
            for branch_uses in (left, right):
                overlap = uses.keys() & branch_uses.keys()
                if overlap:
                    key = min(overlap, key=lambda k: branch_uses[k].start)
                    raise Diagnostic(
                        "R0201",
                        f"variable {names[key]} used twice",
                        branch_uses[key],
                        "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                        related=(uses[key],),
                    )
            if yes.ty != no.ty:
                raise _mismatch(yes.ty, no.ty, no.span, yes.span)
            difference = sorted(left.keys() ^ right.keys())
            if difference:
                variables = ", ".join(names[k] for k in difference)
                raise Diagnostic(
                    "R0205",
                    f"if branches use different variables: {variables}",
                    no.span,
                    "Use the same linear inputs in the two branches.",
                    related=(yes.span,),
                )
            uses.update(left)
            ty = yes.ty
            children = (pred, yes, no)
        else:
            raise Diagnostic(
                "R0001",
                f"unexpected term {expr.kind}",
                expr.span,
                "Use a Boolean literal, variable, function or application.",
            )
        ctx = tuple(sorted(uses))
        node = Node(
            index,
            expr.kind,
            types.setdefault(ty, ty),
            contexts.setdefault(ctx, ctx),
            expr.span,
            binding.id if binding else None,
            expr.name,
            children,
        )
        built.append((node, uses))
    root, _ = built.pop()
    if root.ty != p.ty:
        raise _mismatch(p.ty, root.ty, root.span, p.type_span)
    result = TypedProgram(
        p.name, root.ty, root, p.source, p.filename, tuple(types), tuple(contexts)
    )
    verify_tir(result)
    return result


def verify_tir(p: TypedProgram) -> None:
    verify_tir_fragment(p, p.root, p.ty, (), {})
    if p.shared:
        reachable: set[int] = set()
        stack = [p.root]
        while stack:
            node = stack.pop()
            if node.id not in reachable:
                reachable.add(node.id)
                stack.extend(node.children)
        if not p.shared <= reachable:
            raise IrViolation(p.root, "shared node is not reachable")


def verify_tir_fragment(
    p: TypedProgram,
    root: Node,
    ty: Type,
    ctx: tuple[int, ...],
    bindings: dict[int, tuple[str, Type]],
) -> None:
    """Check the proof tree top down, using only node annotations and lexical scope."""
    end = len(p.source.encode("utf-8"))
    if root.ty != ty or root.ctx != ctx or set(bindings) != set(ctx):
        raise IrViolation(
            root, "root judgment does not match its declared type and context"
        )
    ids: dict[int, Node] = {}
    active: set[int] = set()
    binders = set(bindings)
    scope = dict(bindings)
    names = {name for name, _ in bindings.values()}
    work = [(root, False)]
    while work:
        n, leaving = work.pop()
        b = n.binder
        if leaving:
            active.remove(n.id)
            if n.kind == "Fun" and b is not None:
                names.remove(scope.pop(b)[0])
            continue
        if type(n.id) is not int or not 0 <= n.id < 2**32 or n.id in active:
            raise IrViolation(n, "invalid node id or cycle")
        if n.span.filename != p.filename or not 0 <= n.span.start < n.span.end <= end:
            raise IrViolation(n, "span outside source")
        if (
            any(type(i) is not int or i not in scope for i in n.ctx)
            or tuple(sorted(set(n.ctx))) != n.ctx
        ):
            raise IrViolation(n, "context is not a sorted set of in-scope binders")
        # A DAG edge must resolve to the exact previously verified object.
        # Its entire free context must still be in scope at this new use.
        if n.id in ids:
            if ids[n.id] is not n:
                raise IrViolation(n, "different nodes share an id")
            continue
        ids[n.id] = n
        active.add(n.id)
        work.append((n, True))
        arity = {"True": 0, "False": 0, "Var": 0, "Fun": 1, "App": 2, "If": 3}
        if arity.get(n.kind) != len(n.children):
            raise IrViolation(n, "unknown node kind or wrong arity")
        if n.kind in ("Var", "Fun"):
            if (
                type(b) is not int
                or not 0 <= b < 2**32
                or not n.name
                or not _identifier(n.name)
            ):
                raise IrViolation(n, "bad binder")
        elif b is not None or n.name is not None:
            raise IrViolation(n, "unexpected binder metadata")
        if n.kind == "Var":
            if b is None or scope.get(b) != (n.name, n.ty) or n.ctx != (b,):
                raise IrViolation(n, "variable does not match its binding")
        elif n.kind in ("True", "False"):
            if n.ty != BOOL or n.ctx:
                raise IrViolation(n, "invalid Boolean literal")
        elif n.kind == "Fun":
            if b is None or b in binders or not n.name or n.name in names:
                raise IrViolation(n, "binder id repeated or name shadowed")
            body = n.children[0]
            if not n.ty.arg or n.ty.result != body.ty or set(body.ctx) != {*n.ctx, b}:
                raise IrViolation(n, "function context or type invalid")
            binders.add(b)
            names.add(n.name)
            scope[b] = (n.name, n.ty.arg)
        elif n.kind == "If":
            pred, yes, no = n.children
            if pred.ty != BOOL or yes.ty != no.ty or n.ty != yes.ty:
                raise IrViolation(n, "conditional types disagree")
            if (
                yes.ctx != no.ctx
                or not set(pred.ctx).isdisjoint(yes.ctx)
                or set(n.ctx) != {*pred.ctx, *yes.ctx}
            ):
                raise IrViolation(n, "conditional context is not an exact split")
        else:
            fn, arg = n.children
            if fn.ty.arg != arg.ty or fn.ty.result != n.ty:
                raise IrViolation(n, "application types disagree")
            if not set(fn.ctx).isdisjoint(arg.ctx) or set(n.ctx) != {*fn.ctx, *arg.ctx}:
                raise IrViolation(n, "application does not split its context")
        work.extend((child, False) for child in reversed(n.children))
