use crate::diag::RumError;
use crate::lir::{Layout, Op};
use crate::lower::{lower_regions_and_finish_inner, make_bool_layout_inner};
use crate::smallmap::SmallSet;
use crate::tir::{TirKind, TypedProgram};
use crate::types::Type;
use crate::verify::verify_tir;

/// Canonical argument indices for the minimal identity plan: op 0 has no inputs,
/// op 1 consumes op 0.
pub fn identity_plan_args() -> [i64; 1] {
    [0]
}

/// Check that every op argument index refers strictly to an earlier op.
pub fn args_topo_ordered(op_index: usize, args: &[i64]) -> bool {
    let mut k = 0;
    while k < args.len() {
        if args[k] < 0 || (args[k] as usize) >= op_index {
            return false;
        }
        k += 1;
    }
    true
}

/// Emit a minimal topological identity plan reading slot 0 and outputting it.
pub fn build_identity_plan(shape: &[i64]) -> Vec<Op> {
    let out_args = identity_plan_args();
    vec![
        Op::simple("Input", Vec::new(), shape.to_vec()).with_slot(0),
        Op::simple("Output", out_args.to_vec(), shape.to_vec()),
    ]
}

#[derive(Debug, Clone, Copy)]
pub struct LayoutConfig {
    pub max_dense_elems: u64,
    pub max_nat_support: u64,
    pub max_plan_ops: u64,
    pub slack: u32,
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            max_dense_elems: 1 << 24,
            max_nat_support: 4096,
            max_plan_ops: 1 << 20,
            slack: 0,
        }
    }
}

/// Build and verify a `Layout` without computing the BLAKE3 content hash.
pub fn make_layout_core(program: &TypedProgram, cfg: &LayoutConfig) -> Result<Layout, RumError> {
    make_layout_inner(program, cfg, false)
}

pub fn make_layout(program: &TypedProgram, cfg: &LayoutConfig) -> Result<Layout, RumError> {
    make_layout_inner(program, cfg, true)
}

fn make_layout_inner(
    program: &TypedProgram,
    cfg: &LayoutConfig,
    seal: bool,
) -> Result<Layout, RumError> {
    verify_tir(program)?;
    if cfg.slack != 0 {
        return Err(RumError::layout(
            "R0501",
            "spare dimensions unavailable",
            "Use slack=0.",
        ));
    }
    if !program.externs.is_empty() {
        return lower_regions_and_finish_inner(
            program,
            cfg.max_dense_elems,
            cfg.max_plan_ops,
            cfg.max_nat_support,
            seal,
        );
    }
    for ty in program.types.types() {
        let mut stack = vec![ty];
        while let Some(t) = stack.pop() {
            match t {
                Type::Vec(_) | Type::Nat => {
                    return lower_regions_and_finish_inner(
                        program,
                        cfg.max_dense_elems,
                        cfg.max_plan_ops,
                        cfg.max_nat_support,
                        seal,
                    );
                }
                Type::Fun(a, r) => {
                    stack.push(a);
                    stack.push(r);
                }
                Type::Bool => {}
            }
        }
    }
    let mut seen = SmallSet::new();
    let mut todo = vec![program.root];
    while let Some(nid) = todo.pop() {
        if !seen.insert(nid.0) {
            continue;
        }
        let Some(n) = program.node(nid) else {
            return Err(RumError::lir_violation("invalid node id in layout"));
        };
        if matches!(
            n.kind,
            TirKind::If | TirKind::Iter | TirKind::Zero | TirKind::Numeral | TirKind::Succ
        ) {
            return lower_regions_and_finish_inner(
                program,
                cfg.max_dense_elems,
                cfg.max_plan_ops,
                cfg.max_nat_support,
                seal,
            );
        }
        todo.extend(n.children.iter().copied());
    }
    make_bool_layout_inner(program, cfg.max_dense_elems, cfg.max_plan_ops, seal)
}
