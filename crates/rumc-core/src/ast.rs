use crate::diag::Span;
use crate::types::Type;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HoleSpec {
    pub name: String,
    pub in_type: Type,
    pub out_type: Type,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternDecl {
    pub name: String,
    pub ty: Type,
    pub span: Span,
}

impl PartialEq for ExternDecl {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.ty == other.ty
    }
}

impl Eq for ExternDecl {}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Expr {
    pub kind: String,
    pub span: Span,
    pub name: Option<String>,
    pub param: Option<Type>,
    pub children: Vec<Expr>,
    pub name_span: Option<Span>,
}

impl Expr {
    pub fn new(kind: impl Into<String>, span: Span) -> Self {
        Self {
            kind: kind.into(),
            span,
            name: None,
            param: None,
            children: Vec::new(),
            name_span: None,
        }
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        let mut work = vec![(self, other)];
        while let Some((a, b)) = work.pop() {
            if a.kind != b.kind
                || a.name != b.name
                || a.param != b.param
                || a.children.len() != b.children.len()
            {
                return false;
            }
            for (ca, cb) in a.children.iter().zip(b.children.iter()) {
                work.push((ca, cb));
            }
        }
        true
    }
}

impl Eq for Expr {}

impl Drop for Expr {
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.children);
        while let Some(mut child) = stack.pop() {
            stack.append(&mut child.children);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Program {
    pub name: String,
    pub ty: Type,
    pub root: Expr,
    pub source: String,
    pub filename: String,
    pub span: Span,
    pub type_span: Span,
    pub externs: Vec<ExternDecl>,
}

impl PartialEq for Program {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.ty == other.ty
            && self.root == other.root
            && self.externs == other.externs
    }
}

impl Eq for Program {}

pub fn pretty_program(program: &Program) -> String {
    let mut out = String::new();
    for d in &program.externs {
        let _ = writeln!(out, "extern {} : {}", d.name, d.ty);
    }
    let _ = write!(out, "def {} : {} = ", program.name, program.ty);
    enum Item<'a> {
        Expr(&'a Expr),
        Text(String),
    }
    let mut stack = vec![Item::Expr(&program.root)];
    while let Some(item) = stack.pop() {
        match item {
            Item::Text(s) => out.push_str(&s),
            Item::Expr(term) => match term.kind.as_str() {
                "Fun" => {
                    let arg = term
                        .param
                        .as_ref()
                        .map(|t| t.to_string())
                        .unwrap_or_default();
                    let name = term.name.as_deref().unwrap_or("");
                    let _ = write!(out, "fun {name}: {arg}. ");
                    if let Some(body) = term.children.first() {
                        stack.push(Item::Expr(body));
                    }
                }
                "Succ" => {
                    stack.push(Item::Text(")".to_string()));
                    if let Some(child) = term.children.first() {
                        stack.push(Item::Expr(child));
                    }
                    stack.push(Item::Text("succ (".to_string()));
                }
                "Iter" => {
                    if term.children.len() == 3 {
                        let name = term.name.as_deref().unwrap_or("");
                        stack.push(Item::Text(" }".to_string()));
                        stack.push(Item::Expr(&term.children[2]));
                        stack.push(Item::Text(format!(" ; succ {name} => ")));
                        stack.push(Item::Expr(&term.children[1]));
                        stack.push(Item::Text(" { zero => ".to_string()));
                        stack.push(Item::Expr(&term.children[0]));
                        stack.push(Item::Text("iter ".to_string()));
                    }
                }
                "If" => {
                    if term.children.len() == 3 {
                        stack.push(Item::Expr(&term.children[2]));
                        stack.push(Item::Text(" else ".to_string()));
                        stack.push(Item::Expr(&term.children[1]));
                        stack.push(Item::Text(" then ".to_string()));
                        stack.push(Item::Expr(&term.children[0]));
                        stack.push(Item::Text("if ".to_string()));
                    }
                }
                "App" => {
                    if term.children.len() == 2 {
                        stack.push(Item::Text(")".to_string()));
                        stack.push(Item::Expr(&term.children[1]));
                        stack.push(Item::Text(") (".to_string()));
                        stack.push(Item::Expr(&term.children[0]));
                        stack.push(Item::Text("(".to_string()));
                    }
                }
                _ => {
                    if let Some(name) = &term.name {
                        out.push_str(name);
                    } else {
                        out.push_str(&term.kind.to_lowercase());
                    }
                }
            },
        }
    }
    out
}
