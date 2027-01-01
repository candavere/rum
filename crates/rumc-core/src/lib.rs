pub mod ast;
pub mod check;
pub mod diag;
pub mod hash;
pub mod layout;
pub mod lexer;
pub mod lir;
pub mod lir_opt;
pub mod lower;
pub mod normalize;
pub mod parse;
pub mod resolve;
pub mod smallmap;
pub mod tir;
pub mod types;
pub mod verify;

#[cfg(kani)]
mod kani;
#[cfg(kani)]
mod kani_support;

pub use ast::{pretty_program, Expr, ExternDecl, HoleSpec, Program};
pub use check::{check, check_source};
pub use diag::{RumError, Span};
pub use hash::{canonical, decode_layout, encode_layout, layout_hash};
pub use layout::{make_layout, make_layout_core, LayoutConfig};
pub use lir::{
    show, verify_lir, verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION,
};
pub use lir_opt::{finish, with_powers};
pub use lower::{lower_raw, Budget};
pub use normalize::{expose_inputs, multilinear_slots, normalize, normalize_with_hook};
pub use parse::parse;
pub use tir::{tir_kinds, NodeId, TirKind, TirNode, TypedProgram};
pub use types::{
    checked_prod_u64, dim_expr, eval_dim, numel, CtxArena, CtxId, DimAtom, DimExpr, Type,
    TypeArena, TypeId,
};
pub use verify::{verify_tir, verify_tir_fragment};
