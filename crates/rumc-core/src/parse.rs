use crate::ast::{Expr, ExternDecl, Program};
use crate::diag::{RumError, Span};
use crate::lexer::{
    is_ascii_decimal, is_identifier, parse_u32_ascii, strip_leading_zeros, Lexer, Token,
};
use crate::types::Type;

struct Parser<'a> {
    lexer: Lexer<'a>,
    cur: Token<'a>,
    last_end: usize,
    filename: &'a str,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str, filename: &'a str) -> Result<Self, RumError> {
        let mut lexer = Lexer::new(source, filename);
        let cur = lexer.next_token()?;
        let last_end = cur.end;
        Ok(Self {
            lexer,
            cur,
            last_end,
            filename,
        })
    }

    fn current(&self) -> Token<'a> {
        self.cur
    }

    fn expected(&self, what: &str) -> RumError {
        let tok = self.cur;
        #[cfg(not(kani))]
        {
            let (code, found) = if tok.value.is_empty() {
                ("R0002", "end of input".to_string())
            } else {
                let mut s = String::with_capacity(tok.value.len() + 2);
                s.push('\'');
                s.push_str(tok.value);
                s.push('\'');
                ("R0001", s)
            };
            let mut msg = String::with_capacity(17 + what.len() + found.len());
            msg.push_str("expected ");
            msg.push_str(what);
            msg.push_str(", found ");
            msg.push_str(&found);
            let mut hint = String::with_capacity(13 + what.len());
            hint.push_str("Supply ");
            hint.push_str(what);
            hint.push_str(" here.");
            RumError::diagnostic(code, msg, tok.span(self.filename), hint)
        }
        #[cfg(kani)]
        {
            let _ = what;
            let code = if tok.value.is_empty() {
                "R0002"
            } else {
                "R0001"
            };
            RumError::diagnostic(
                code,
                "unexpected token",
                tok.span(self.filename),
                "Supply valid syntax here.",
            )
        }
    }

    fn take(&mut self, word: &str) -> Result<Token<'a>, RumError> {
        let ok = if word == "identifier" {
            is_identifier(self.cur.value)
        } else {
            self.cur.value == word
        };
        if !ok {
            return Err(self.expected(word));
        }
        let tok = self.cur;
        self.last_end = tok.end;
        if !tok.value.is_empty() {
            self.cur = self.lexer.next_token()?;
        }
        Ok(tok)
    }

    fn span(&self, start: usize) -> Span {
        Span::new(self.filename, start, self.last_end)
    }

    fn type_expr(&mut self) -> Result<Type, RumError> {
        let mut groups: Vec<Vec<Type>> = vec![Vec::new()];
        loop {
            let word = self.cur.value;
            if word == "(" {
                self.take("(")?;
                groups.push(Vec::new());
                continue;
            }
            let atom = if word == "Nat" {
                self.take("Nat")?;
                Type::Nat
            } else if word == "Vec" {
                self.take("Vec")?;
                self.take("[")?;
                let num_tok = self.cur;
                if !is_ascii_decimal(num_tok.value) {
                    return Err(self.expected("a vector dimension"));
                }
                self.take(num_tok.value)?;
                self.take("]")?;
                let size =
                    parse_u32_ascii(strip_leading_zeros(num_tok.value)).ok_or_else(|| {
                        RumError::diagnostic(
                            "R0003",
                            "numeral above u32",
                            num_tok.span(self.filename),
                            "Use at most 4294967295.",
                        )
                    })?;
                Type::Vec(size)
            } else {
                self.take("Bool")?;
                Type::Bool
            };
            if let Some(top) = groups.last_mut() {
                top.push(atom);
            }
            while self.cur.value != "->" {
                let mut chain = match groups.pop() {
                    Some(c) => c,
                    None => return Err(self.expected("type")),
                };
                let mut result = match chain.pop() {
                    Some(t) => t,
                    None => return Err(self.expected("type")),
                };
                while let Some(arg) = chain.pop() {
                    result = Type::fun(arg, result);
                }
                if groups.is_empty() {
                    return Ok(result);
                }
                self.take(")")?;
                if let Some(top) = groups.last_mut() {
                    top.push(result);
                }
            }
            self.take("->")?;
        }
    }

    fn term(&mut self) -> Result<Expr, RumError> {
        enum Task<'a> {
            Term,
            Arg,
            More(usize),
            Join(usize),
            Group(usize),
            Wrap(usize, Token<'a>, Type),
            Shift(usize),
            Conditional(usize),
            Step(usize),
            Iterate(usize, Token<'a>),
            Expect(&'static str),
        }

        #[cfg(not(kani))]
        const MAX_PARSE_DEPTH: usize = 16384;
        #[cfg(kani)]
        const MAX_PARSE_DEPTH: usize = 20;
        let mut tasks = vec![Task::Term];
        let mut values: Vec<Expr> = Vec::new();
        while let Some(task) = tasks.pop() {
            if tasks.len() > MAX_PARSE_DEPTH {
                return Err(RumError::diagnostic(
                    "R0001",
                    "nesting depth limit exceeded",
                    self.cur.span(self.filename),
                    "Reduce expression nesting.",
                ));
            }
            match task {
                Task::Expect(kw) => {
                    self.take(kw)?;
                }
                Task::Step(start) => {
                    self.take(";")?;
                    self.take("succ")?;
                    let name = self.take("identifier")?;
                    self.take("=>")?;
                    tasks.push(Task::Iterate(start, name));
                    tasks.push(Task::Term);
                }
                Task::Iterate(start, binder) => {
                    self.take("}")?;
                    let (Some(step), Some(base), Some(count)) =
                        (values.pop(), values.pop(), values.pop())
                    else {
                        return Err(self.expected("iteration term"));
                    };
                    let mut node = Expr::new("Iter", self.span(start));
                    node.name = Some(binder.value.to_string());
                    node.name_span = Some(binder.span(self.filename));
                    node.children = vec![count, base, step];
                    values.push(node);
                }
                Task::Shift(start) => {
                    let Some(operand) = values.pop() else {
                        return Err(self.expected("successor operand"));
                    };
                    let mut node = Expr::new("Succ", self.span(start));
                    node.children = vec![operand];
                    values.push(node);
                }
                Task::Conditional(start) => {
                    let (Some(no), Some(yes), Some(pred)) =
                        (values.pop(), values.pop(), values.pop())
                    else {
                        return Err(self.expected("conditional branch"));
                    };
                    let mut node = Expr::new("If", self.span(start));
                    node.children = vec![pred, yes, no];
                    values.push(node);
                }
                Task::Wrap(start, binder, param) => {
                    let Some(body) = values.pop() else {
                        return Err(self.expected("function body"));
                    };
                    let mut node = Expr::new("Fun", self.span(start));
                    node.name = Some(binder.value.to_string());
                    node.name_span = Some(binder.span(self.filename));
                    node.param = Some(param);
                    node.children = vec![body];
                    values.push(node);
                }
                Task::Group(start) => {
                    self.take(")")?;
                    if let Some(last) = values.last_mut() {
                        last.span = self.span(start);
                    }
                }
                Task::Join(start) => {
                    let (Some(arg), Some(func)) = (values.pop(), values.pop()) else {
                        return Err(self.expected("application operand"));
                    };
                    let mut node = Expr::new("App", self.span(start));
                    node.children = vec![func, arg];
                    values.push(node);
                }
                Task::More(start) => {
                    let word = self.cur.value;
                    if is_identifier(word)
                        || is_ascii_decimal(word)
                        || matches!(word, "(" | "true" | "false" | "zero" | "succ")
                    {
                        tasks.push(Task::More(start));
                        tasks.push(Task::Join(start));
                        tasks.push(Task::Arg);
                    }
                }
                Task::Term | Task::Arg => {
                    let tok = self.cur;
                    let word = tok.value;
                    if matches!(task, Task::Term) && word == "if" {
                        self.take("if")?;
                        tasks.push(Task::Conditional(tok.start));
                        tasks.push(Task::Term);
                        tasks.push(Task::Expect("else"));
                        tasks.push(Task::Term);
                        tasks.push(Task::Expect("then"));
                        tasks.push(Task::Term);
                    } else if matches!(task, Task::Term) && word == "iter" {
                        self.take("iter")?;
                        tasks.push(Task::Step(tok.start));
                        tasks.push(Task::Term);
                        tasks.push(Task::Expect("=>"));
                        tasks.push(Task::Expect("zero"));
                        tasks.push(Task::Expect("{"));
                        tasks.push(Task::Term);
                    } else if matches!(task, Task::Term) && word == "fun" {
                        self.take("fun")?;
                        let name = self.take("identifier")?;
                        self.take(":")?;
                        let ty = self.type_expr()?;
                        self.take(".")?;
                        tasks.push(Task::Wrap(tok.start, name, ty));
                        tasks.push(Task::Term);
                    } else {
                        if matches!(task, Task::Term) {
                            tasks.push(Task::More(tok.start));
                        }
                        if word == "(" {
                            self.take("(")?;
                            tasks.push(Task::Group(tok.start));
                            tasks.push(Task::Term);
                        } else if word == "succ" {
                            self.take("succ")?;
                            tasks.push(Task::Shift(tok.start));
                            tasks.push(Task::Arg);
                        } else if is_ascii_decimal(word) {
                            self.take(word)?;
                            let mut node = Expr::new("Numeral", tok.span(self.filename));
                            node.name = Some(strip_leading_zeros(word).to_string());
                            values.push(node);
                        } else if matches!(word, "true" | "false" | "zero") {
                            self.take(word)?;
                            let kind = match word {
                                "true" => "True",
                                "false" => "False",
                                _ => "Zero",
                            };
                            values.push(Expr::new(kind, tok.span(self.filename)));
                        } else if is_identifier(word) {
                            self.take("identifier")?;
                            let sp = tok.span(self.filename);
                            let mut node = Expr::new("Var", sp.clone());
                            node.name = Some(tok.value.to_string());
                            node.name_span = Some(sp);
                            values.push(node);
                        } else {
                            return Err(self.expected(
                                "a literal, successor, variable, function or grouped expression",
                            ));
                        }
                    }
                }
            }
        }
        values.pop().ok_or_else(|| self.expected("an expression"))
    }
}

pub fn parse(source: &str, filename: &str) -> Result<Program, RumError> {
    if source.is_empty() {
        return Err(RumError::diagnostic(
            "R0002",
            "expected def, found end of input",
            Span::new(filename, 0, 0),
            "Supply def here.",
        ));
    }
    let mut p = Parser::new(source, filename)?;
    let start = p.current().start;
    let mut externs = Vec::new();
    while p.current().value == "extern" {
        p.take("extern")?;
        let external = p.take("identifier")?;
        p.take(":")?;
        let ty = p.type_expr()?;
        externs.push(ExternDecl {
            name: external.value.to_string(),
            ty,
            span: external.span(filename),
        });
    }
    p.take("def")?;
    let name = p.take("identifier")?.value.to_string();
    p.take(":")?;
    let type_start = p.current().start;
    let ty = p.type_expr()?;
    let type_span = p.span(type_start);
    p.take("=")?;
    let root = p.term()?;
    if !p.current().value.is_empty() {
        return Err(p.expected("end of input"));
    }
    let span = p.span(start);
    Ok(Program {
        name,
        ty,
        root,
        source: source.to_string(),
        filename: filename.to_string(),
        span,
        type_span,
        externs,
    })
}
