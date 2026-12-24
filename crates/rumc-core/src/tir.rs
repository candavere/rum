use crate::ast::HoleSpec;
use crate::diag::Span;
use crate::types::{CtxArena, CtxId, Type, TypeArena, TypeId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub struct NodeId(pub u32);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub enum TirKind {
    True,
    False,
    Var,
    Extern,
    Fun,
    App,
    If,
    Numeral,
    Zero,
    Succ,
    Iter,
}

impl TirKind {
    pub const ALL: [TirKind; 11] = [
        TirKind::True,
        TirKind::False,
        TirKind::Var,
        TirKind::Extern,
        TirKind::Fun,
        TirKind::App,
        TirKind::If,
        TirKind::Numeral,
        TirKind::Zero,
        TirKind::Succ,
        TirKind::Iter,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            TirKind::True => "True",
            TirKind::False => "False",
            TirKind::Var => "Var",
            TirKind::Extern => "Extern",
            TirKind::Fun => "Fun",
            TirKind::App => "App",
            TirKind::If => "If",
            TirKind::Numeral => "Numeral",
            TirKind::Zero => "Zero",
            TirKind::Succ => "Succ",
            TirKind::Iter => "Iter",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "True" => Some(TirKind::True),
            "False" => Some(TirKind::False),
            "Var" => Some(TirKind::Var),
            "Extern" => Some(TirKind::Extern),
            "Fun" => Some(TirKind::Fun),
            "App" => Some(TirKind::App),
            "If" => Some(TirKind::If),
            "Numeral" => Some(TirKind::Numeral),
            "Zero" => Some(TirKind::Zero),
            "Succ" => Some(TirKind::Succ),
            "Iter" => Some(TirKind::Iter),
            _ => None,
        }
    }

    pub fn arity(self) -> usize {
        match self {
            TirKind::True
            | TirKind::False
            | TirKind::Var
            | TirKind::Extern
            | TirKind::Numeral
            | TirKind::Zero => 0,
            TirKind::Fun | TirKind::Succ => 1,
            TirKind::App => 2,
            TirKind::If | TirKind::Iter => 3,
        }
    }
}

pub fn tir_kinds() -> Vec<&'static str> {
    TirKind::ALL.iter().map(|k| k.as_str()).collect()
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TirNode {
    pub id: NodeId,
    pub kind: TirKind,
    pub ty: TypeId,
    pub ctx: CtxId,
    pub span: Span,
    pub binder: Option<u32>,
    pub name: Option<String>,
    pub children: Vec<NodeId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TypedProgram {
    pub name: String,
    pub ty: TypeId,
    pub root: NodeId,
    pub source: String,
    pub filename: String,
    pub types: TypeArena,
    pub contexts: CtxArena,
    pub nodes: Vec<TirNode>,
    pub shared: BTreeSet<u32>,
    pub externs: Vec<HoleSpec>,
}

impl TypedProgram {
    pub fn to_json(&self) -> Result<String, crate::diag::RumError> {
        serde_json::to_string(self).map_err(|e| {
            crate::diag::RumError::lir_violation(crate::diag::diag_msg!("tir json: {e}"))
        })
    }

    pub fn node(&self, id: NodeId) -> Option<&TirNode> {
        self.nodes.get(id.0 as usize)
    }

    pub fn ty_of(&self, id: TypeId) -> Option<&Type> {
        self.types.get(id)
    }

    pub fn ctx_of(&self, id: CtxId) -> Option<&[u32]> {
        self.contexts.get(id)
    }

    pub fn root_node(&self) -> Option<&TirNode> {
        self.node(self.root)
    }

    pub fn root_ty(&self) -> Option<&Type> {
        self.ty_of(self.ty)
    }

    pub fn pretty(&self) -> String {
        let mut out = String::new();
        for h in &self.externs {
            let ty = Type::fun(h.in_type.clone(), h.out_type.clone());
            let _ = writeln!(out, "extern {} : {}", h.name, ty);
        }
        if let Some(ty) = self.root_ty() {
            let _ = write!(out, "def {} : {} = ", self.name, ty);
        }
        enum Item {
            Node(NodeId),
            Text(String),
        }
        let mut stack = vec![Item::Node(self.root)];
        while let Some(item) = stack.pop() {
            match item {
                Item::Text(s) => out.push_str(&s),
                Item::Node(nid) => {
                    let Some(term) = self.node(nid) else {
                        continue;
                    };
                    match term.kind {
                        TirKind::Fun => {
                            let arg = self
                                .ty_of(term.ty)
                                .and_then(|t| t.as_fun())
                                .map(|(a, _)| a.to_string())
                                .unwrap_or_default();
                            let name = term.name.as_deref().unwrap_or("");
                            let _ = write!(out, "fun {name}: {arg}. ");
                            if let Some(&body) = term.children.first() {
                                stack.push(Item::Node(body));
                            }
                        }
                        TirKind::Succ => {
                            stack.push(Item::Text(")".to_string()));
                            if let Some(&child) = term.children.first() {
                                stack.push(Item::Node(child));
                            }
                            stack.push(Item::Text("succ (".to_string()));
                        }
                        TirKind::Iter => {
                            if term.children.len() == 3 {
                                let name = term.name.as_deref().unwrap_or("");
                                stack.push(Item::Text(" }".to_string()));
                                stack.push(Item::Node(term.children[2]));
                                stack.push(Item::Text(format!(" ; succ {name} => ")));
                                stack.push(Item::Node(term.children[1]));
                                stack.push(Item::Text(" { zero => ".to_string()));
                                stack.push(Item::Node(term.children[0]));
                                stack.push(Item::Text("iter ".to_string()));
                            }
                        }
                        TirKind::If => {
                            if term.children.len() == 3 {
                                stack.push(Item::Node(term.children[2]));
                                stack.push(Item::Text(" else ".to_string()));
                                stack.push(Item::Node(term.children[1]));
                                stack.push(Item::Text(" then ".to_string()));
                                stack.push(Item::Node(term.children[0]));
                                stack.push(Item::Text("if ".to_string()));
                            }
                        }
                        TirKind::App => {
                            if term.children.len() == 2 {
                                stack.push(Item::Text(")".to_string()));
                                stack.push(Item::Node(term.children[1]));
                                stack.push(Item::Text(") (".to_string()));
                                stack.push(Item::Node(term.children[0]));
                                stack.push(Item::Text("(".to_string()));
                            }
                        }
                        _ => {
                            if let Some(name) = &term.name {
                                out.push_str(name);
                            } else {
                                out.push_str(&term.kind.as_str().to_lowercase());
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
