use crate::diag::RumError;
use crate::lexer::parse_u64_ascii;
#[cfg(not(kani))]
use crate::lir::{
    verify_lir, verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION,
};
#[cfg(kani)]
use crate::lir::{verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION};
use crate::lir_opt::{finish_inner, with_powers};
use crate::normalize::{expose_inputs, normalize};
use crate::smallmap::{SmallMap, SmallSet};
use crate::tir::{NodeId, TirKind, TypedProgram};
use crate::types::{checked_prod_u64, Type};

/// Key distinguishing source binders from DAG node captures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CaptureKey {
    Binder(u32),
    Node(u32),
}

#[derive(Debug, Clone)]
pub struct ValueRef {
    pub ref_idx: i64,
    pub ty: Type,
}

#[derive(Debug, Clone)]
struct Projection {
    coords: Vec<u64>,
    support: u64,
}

pub struct Budget {
    pub root_span: crate::diag::Span,
    pub root_kind: TirKind,
    pub root_ty: String,
    pub max_nat_support: u64,
    pub shared: SmallSet<u32>,
    pub dense: u64,
    pub ops: u64,
    pub used: u64,
    pub basis_ops: u64,
    pub dense_buffers: u64,
    pub largest_buffer_name: String,
    pub largest_buffer_elems: u64,
    pub power_elems: u64,
    pub power_ops: u64,
    pub buffers: Vec<Buffer>,
    pub holes: SmallMap<String, i64>,
    pub external: SmallMap<u32, bool>,
    nat_cache: SmallMap<u32, bool>,
}

impl Budget {
    pub fn new(
        program: &TypedProgram,
        max_dense: u64,
        max_ops: u64,
        shared: SmallSet<u32>,
        max_nat_support: u64,
    ) -> Result<Self, RumError> {
        let root_node = &program.nodes[program.root.0 as usize];
        #[cfg(not(kani))]
        let root_ty = program
            .root_ty()
            .map(|t| format!("{t}"))
            .unwrap_or_else(|| "unknown".to_string());
        #[cfg(kani)]
        let root_ty = String::new();
        let mut budget = Self {
            root_span: root_node.span.clone(),
            root_kind: root_node.kind,
            root_ty,
            max_nat_support,
            shared,
            dense: max_dense,
            ops: max_ops,
            used: 0,
            basis_ops: 0,
            dense_buffers: 0,
            largest_buffer_name: "none".to_string(),
            largest_buffer_elems: 0,
            power_elems: 0,
            power_ops: 0,
            buffers: Vec::new(),
            holes: program
                .externs
                .iter()
                .enumerate()
                .map(|(i, h)| (h.name.clone(), i as i64))
                .collect(),
            external: SmallMap::new(),
            nat_cache: SmallMap::new(),
        };
        budget.has_nat(program, program.root)?;
        Ok(budget)
    }

    pub fn has_nat(&mut self, program: &TypedProgram, root: NodeId) -> Result<bool, RumError> {
        enum Step {
            Visit(NodeId),
            Finish(NodeId),
        }
        let mut todo = vec![Step::Visit(root)];
        while let Some(step) = todo.pop() {
            let nid = match step {
                Step::Visit(nid) => {
                    if self.nat_cache.contains_key(&nid.0) {
                        continue;
                    }
                    let node = &program.nodes[nid.0 as usize];
                    if !node.children.is_empty() {
                        todo.push(Step::Finish(nid));
                        for &c in node.children.iter().rev() {
                            todo.push(Step::Visit(c));
                        }
                        continue;
                    }
                    nid
                }
                Step::Finish(nid) => {
                    if self.nat_cache.contains_key(&nid.0) {
                        continue;
                    }
                    nid
                }
            };
            let node = &program.nodes[nid.0 as usize];
            if matches!(node.kind, TirKind::Zero | TirKind::Numeral) {
                let val: u64 = parse_u64_ascii(node.name.as_deref().unwrap_or("0")).unwrap_or(0);
                let needed = val.checked_add(1).ok_or_else(|| {
                    RumError::layout_with_span(
                        "R0404",
                        crate::diag::diag_msg!(
                            "natural needs >u64 coordinates, budget {}",
                            self.max_nat_support
                        ),
                        self.root_span.clone(),
                        "Raise max_nat_support.",
                    )
                })?;
                self.check_support(needed)?;
            }
            if node.kind == TirKind::Iter {
                if let Some(ty) = program.ty_of(node.ty) {
                    if ty.is_fun() {
                        let _ = ty.dim()?;
                    }
                }
            }
            let is_ext = node.kind == TirKind::Extern
                || node
                    .children
                    .iter()
                    .any(|c| self.external.get(&c.0).copied().unwrap_or(false));
            let is_nat = program.ty_of(node.ty) == Some(&Type::Nat)
                || node
                    .children
                    .iter()
                    .any(|c| self.nat_cache.get(&c.0).copied().unwrap_or(false));
            self.external.insert(nid.0, is_ext);
            self.nat_cache.insert(nid.0, is_nat);
        }
        Ok(self.nat_cache.get(&root.0).copied().unwrap_or(false))
    }

    pub fn check_support(&self, length: u64) -> Result<(), RumError> {
        if length > self.max_nat_support {
            return Err(RumError::layout_with_span(
                "R0404",
                crate::diag::diag_msg!(
                    "natural needs {} coordinates, budget {}",
                    length,
                    self.max_nat_support
                ),
                self.root_span.clone(),
                "Raise max_nat_support.",
            ));
        }
        Ok(())
    }

    pub fn basis_step(&mut self, count: u64) -> Result<(), RumError> {
        self.basis_ops = self.basis_ops.saturating_add(count);
        if self.basis_ops > self.ops {
            return Err(RumError::layout_with_span(
                "R0405",
                crate::diag::diag_msg!("closure coordinate evaluation exceeded {} steps", self.ops),
                self.root_span.clone(),
                "Pass a function input or raise max_plan_ops.",
            ));
        }
        Ok(())
    }

    pub fn note_buffer(&mut self, name: &str, elems: u64) {
        if elems >= self.largest_buffer_elems {
            self.largest_buffer_elems = elems;
            #[cfg(not(kani))]
            {
                self.largest_buffer_name = name.to_string();
            }
            #[cfg(kani)]
            {
                let _ = name;
            }
        }
    }

    pub fn reserve_for(&self, n: u64, label: &str, ty_name: &str) -> Result<(), RumError> {
        if n > self.dense {
            return Err(RumError::layout_with_span(
                "R0402",
                crate::diag::diag_msg!(
                    "materialization needs {} elements, budget {}; largest buffer {} ({} elems), type {} ({})",
                    n,
                    self.dense,
                    self.largest_buffer_name,
                    self.largest_buffer_elems,
                    ty_name,
                    label
                ),
                self.root_span.clone(),
                "Use a factored function or raise max_dense_elems.",
            ));
        }
        Ok(())
    }

    pub fn reserve(&self, n: u64) -> Result<(), RumError> {
        self.reserve_for(n, "tensor", &self.root_ty)
    }

    pub fn emit_op(&mut self, op: Op, plan: &mut Vec<Op>) -> Result<ValueRef, RumError> {
        self.used = self.used.saturating_add(1);
        if self.used > self.ops {
            return Err(RumError::layout_with_span(
                "R0405",
                crate::diag::diag_msg!("plan needs at least {} operations, budget {}; exceeded while emitting {} in a {} term", self.used, self.ops, op.tag, self.root_kind.as_str()),
                self.root_span.clone(),
                "Pass a function input or raise max_plan_ops.",
            ));
        }
        if op.ty.as_ref() != Some(&Type::Nat)
            && !matches!(op.tag.as_str(), "Input" | "Param" | "Reshape" | "Output")
        {
            let elems = checked_prod_u64(&op.shape)?;
            #[cfg(not(kani))]
            let ty_str = op
                .ty
                .as_ref()
                .map(|t| format!("{t}"))
                .unwrap_or_else(|| self.root_ty.clone());
            #[cfg(kani)]
            let ty_str = "";
            self.reserve_for(elems, &op.tag, &ty_str)?;
        }
        let ty = op.ty.clone().unwrap_or(Type::Bool);
        let ref_idx = plan.len() as i64;
        plan.push(op);
        Ok(ValueRef { ref_idx, ty })
    }
}

fn natural_index(node: &crate::tir::TirNode, budget: &Budget) -> Result<(u64, u64), RumError> {
    let idx = parse_u64_ascii(node.name.as_deref().unwrap_or("0")).unwrap_or(0);
    let support = idx.checked_add(1).ok_or_else(|| {
        RumError::layout(
            "R0404",
            "natural support overflow",
            "Raise max_nat_support.",
        )
    })?;
    budget.check_support(support)?;
    Ok((idx, support))
}

pub fn coordinates(
    program: &TypedProgram,
    root: NodeId,
    env: &SmallMap<CaptureKey, Vec<u64>>,
    budget: &mut Budget,
) -> Result<Vec<u64>, RumError> {
    let init_env: SmallMap<CaptureKey, Projection> = env
        .iter()
        .map(|(&k, v)| {
            (
                k,
                Projection {
                    coords: v.clone(),
                    support: 0,
                },
            )
        })
        .collect();
    let proj = eval_basis(program, root, init_env, budget)?;
    Ok(proj.coords)
}

fn eval_basis(
    program: &TypedProgram,
    root: NodeId,
    init_env: SmallMap<CaptureKey, Projection>,
    budget: &mut Budget,
) -> Result<Projection, RumError> {
    enum Frame {
        Enter(NodeId, SmallMap<CaptureKey, Projection>),
        SuccDone,
        IterCount(NodeId, NodeId, u32, bool, SmallMap<CaptureKey, Projection>),
        IterBase {
            step: NodeId,
            binder: u32,
            weights: Projection,
            has_nat: bool,
        },
        IterStep {
            step: NodeId,
            binder: u32,
            used: SmallMap<u64, usize>,
            index: u64,
            horizon: u64,
            longest: u64,
            out: Vec<u64>,
            is_nat: bool,
        },
        IfCond {
            yes: NodeId,
            no: NodeId,
            env: SmallMap<CaptureKey, Projection>,
            nat_branch: bool,
        },
        IfNatLeft {
            no: NodeId,
            env: SmallMap<CaptureKey, Projection>,
            axes: Vec<u64>,
        },
        IfNatRight {
            axes: Vec<u64>,
            left: Projection,
        },
        IfPure {
            yes: NodeId,
            no: NodeId,
            env: SmallMap<CaptureKey, Projection>,
            axes: Vec<u64>,
            pos: usize,
            out: Vec<u64>,
        },
        AppArg {
            fn_node: NodeId,
            arg_cols: u64,
            fn_has_nat: bool,
            env: SmallMap<CaptureKey, Projection>,
        },
        AppFn {
            arg_cols: u64,
            xs: Vec<u64>,
        },
        FunCols {
            body: NodeId,
            binder: u32,
            cols: u64,
            j: u64,
            env: SmallMap<CaptureKey, Projection>,
            entries: Vec<u64>,
        },
    }

    let mut stack = vec![Frame::Enter(root, init_env)];
    let mut result: Option<Projection> = None;

    loop {
        if let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(nid, env) => {
                    budget.basis_step(1)?;
                    if let Some(p) = env.get(&CaptureKey::Node(nid.0)) {
                        result = Some(p.clone());
                        continue;
                    }
                    let node = &program.nodes[nid.0 as usize];
                    match node.kind {
                        TirKind::Var => {
                            let b = node.binder.ok_or_else(|| {
                                RumError::ir_violation(
                                    nid.0 as u64,
                                    node.span.clone(),
                                    "missing binder",
                                )
                            })?;
                            let p = env.get(&CaptureKey::Binder(b)).ok_or_else(|| {
                                RumError::ir_violation(
                                    nid.0 as u64,
                                    node.span.clone(),
                                    "unbound var in basis",
                                )
                            })?;
                            result = Some(p.clone());
                        }
                        TirKind::True | TirKind::False => {
                            result = Some(Projection {
                                coords: vec![if node.kind == TirKind::True { 0 } else { 1 }],
                                support: 0,
                            });
                        }
                        TirKind::Zero | TirKind::Numeral => {
                            let (idx, sup) = natural_index(node, budget)?;
                            result = Some(Projection {
                                coords: vec![idx],
                                support: sup,
                            });
                        }
                        TirKind::Succ => {
                            stack.push(Frame::SuccDone);
                            stack.push(Frame::Enter(node.children[0], env));
                        }
                        TirKind::Iter => {
                            let count = node.children[0];
                            let base = node.children[1];
                            let step = node.children[2];
                            let b = node.binder.ok_or_else(|| {
                                RumError::ir_violation(
                                    nid.0 as u64,
                                    node.span.clone(),
                                    "missing binder",
                                )
                            })?;
                            let is_nat = program.ty_of(node.ty) == Some(&Type::Nat);
                            let step_nat = budget.has_nat(program, step)?;
                            stack.push(Frame::IterCount(
                                base,
                                step,
                                b,
                                is_nat || step_nat,
                                env.clone(),
                            ));
                            stack.push(Frame::Enter(count, env));
                        }
                        TirKind::If => {
                            let cond = node.children[0];
                            let yes = node.children[1];
                            let no = node.children[2];
                            let nat_branch =
                                budget.has_nat(program, yes)? || budget.has_nat(program, no)?;
                            stack.push(Frame::IfCond {
                                yes,
                                no,
                                env: env.clone(),
                                nat_branch,
                            });
                            stack.push(Frame::Enter(cond, env));
                        }
                        TirKind::App => {
                            let fn_node = node.children[0];
                            let arg_node = node.children[1];
                            let arg_cols = program
                                .ty_of(program.nodes[arg_node.0 as usize].ty)
                                .ok_or_else(|| RumError::lir_violation("missing arg type"))?
                                .dim()?;
                            let fn_has_nat = budget.has_nat(program, fn_node)?;
                            stack.push(Frame::AppArg {
                                fn_node,
                                arg_cols,
                                fn_has_nat,
                                env: env.clone(),
                            });
                            stack.push(Frame::Enter(arg_node, env));
                        }
                        TirKind::Fun => {
                            let ty = program
                                .ty_of(node.ty)
                                .ok_or_else(|| RumError::lir_violation("missing fun type"))?;
                            let Some((dom, _)) = ty.as_fun() else {
                                return Err(RumError::lir_violation("expected fun type"));
                            };
                            if ty.dim()? == 0 {
                                result = Some(Projection {
                                    coords: Vec::new(),
                                    support: 0,
                                });
                                continue;
                            }
                            let cols = dom.dim()?;
                            budget.basis_step(cols)?;
                            let b = node.binder.ok_or_else(|| {
                                RumError::ir_violation(
                                    nid.0 as u64,
                                    node.span.clone(),
                                    "missing binder",
                                )
                            })?;
                            let body = node.children[0];
                            let mut next_env = env.clone();
                            next_env.insert(
                                CaptureKey::Binder(b),
                                Projection {
                                    coords: vec![0],
                                    support: 0,
                                },
                            );
                            stack.push(Frame::FunCols {
                                body,
                                binder: b,
                                cols,
                                j: 0,
                                env,
                                entries: Vec::new(),
                            });
                            stack.push(Frame::Enter(body, next_env));
                        }
                        TirKind::Extern => {
                            return Err(RumError::lir_violation(
                                "cannot evaluate extern at compile time",
                            ));
                        }
                    }
                }
                Frame::SuccDone => {
                    let x = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing succ operand"))?;
                    let sup = x.support.checked_add(1).ok_or_else(|| {
                        RumError::layout(
                            "R0404",
                            "natural support overflow",
                            "Raise max_nat_support.",
                        )
                    })?;
                    budget.check_support(sup)?;
                    result = Some(Projection {
                        coords: x.coords.into_iter().map(|i| i + 1).collect(),
                        support: sup,
                    });
                }
                Frame::IterCount(base, step, binder, has_nat, env) => {
                    let weights = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing iter count"))?;
                    stack.push(Frame::IterBase {
                        step,
                        binder,
                        weights,
                        has_nat,
                    });
                    stack.push(Frame::Enter(base, env));
                }
                Frame::IterBase {
                    step,
                    binder,
                    weights,
                    has_nat,
                } => {
                    let state = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing iter base"))?;
                    let is_nat = has_nat;
                    let mut used: SmallMap<u64, usize> = SmallMap::new();
                    for &w in &weights.coords {
                        *used.get_or_insert_with(w, || 0) += 1;
                    }
                    let horizon = if has_nat {
                        weights.support
                    } else {
                        used.keys().next_back().map(|&m| m + 1).unwrap_or(0)
                    };
                    if horizon == 0 {
                        result = Some(Projection {
                            coords: Vec::new(),
                            support: 0,
                        });
                        continue;
                    }
                    let mut out = Vec::new();
                    let longest = state.support;
                    if let Some(&cnt) = used.get(&0) {
                        budget
                            .basis_step((cnt as u64).saturating_mul(state.coords.len() as u64))?;
                        for _ in 0..cnt {
                            out.extend_from_slice(&state.coords);
                        }
                    }
                    if horizon == 1 {
                        result = Some(Projection {
                            coords: out,
                            support: if is_nat { longest } else { 0 },
                        });
                    } else {
                        let mut step_env = SmallMap::new();
                        step_env.insert(CaptureKey::Binder(binder), state);
                        stack.push(Frame::IterStep {
                            step,
                            binder,
                            used,
                            index: 1,
                            horizon,
                            longest,
                            out,
                            is_nat,
                        });
                        stack.push(Frame::Enter(step, step_env));
                    }
                }
                Frame::IterStep {
                    step,
                    binder,
                    used,
                    index,
                    horizon,
                    mut longest,
                    mut out,
                    is_nat,
                } => {
                    let state = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing iter step"))?;
                    longest = longest.max(state.support);
                    if let Some(&cnt) = used.get(&index) {
                        budget
                            .basis_step((cnt as u64).saturating_mul(state.coords.len() as u64))?;
                        for _ in 0..cnt {
                            out.extend_from_slice(&state.coords);
                        }
                    }
                    if index + 1 < horizon {
                        let mut step_env = SmallMap::new();
                        step_env.insert(CaptureKey::Binder(binder), state);
                        stack.push(Frame::IterStep {
                            step,
                            binder,
                            used,
                            index: index + 1,
                            horizon,
                            longest,
                            out,
                            is_nat,
                        });
                        stack.push(Frame::Enter(step, step_env));
                    } else {
                        result = Some(Projection {
                            coords: out,
                            support: if is_nat { longest } else { 0 },
                        });
                    }
                }
                Frame::IfCond {
                    yes,
                    no,
                    env,
                    nat_branch,
                } => {
                    let axes = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing if cond"))?
                        .coords;
                    if nat_branch {
                        stack.push(Frame::IfNatLeft {
                            no,
                            env: env.clone(),
                            axes,
                        });
                        stack.push(Frame::Enter(yes, env));
                    } else if axes.is_empty() {
                        result = Some(Projection {
                            coords: Vec::new(),
                            support: 0,
                        });
                    } else {
                        let target = if axes[0] == 0 { yes } else { no };
                        stack.push(Frame::IfPure {
                            yes,
                            no,
                            env: env.clone(),
                            axes,
                            pos: 0,
                            out: Vec::new(),
                        });
                        stack.push(Frame::Enter(target, env));
                    }
                }
                Frame::IfNatLeft { no, env, axes } => {
                    let left = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing then"))?;
                    stack.push(Frame::IfNatRight { axes, left });
                    stack.push(Frame::Enter(no, env));
                }
                Frame::IfNatRight { axes, left } => {
                    let right = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing else"))?;
                    let mut out = Vec::new();
                    for i in axes {
                        if i == 0 {
                            out.extend_from_slice(&left.coords);
                        } else {
                            out.extend_from_slice(&right.coords);
                        }
                    }
                    result = Some(Projection {
                        coords: out,
                        support: left.support.max(right.support),
                    });
                }
                Frame::IfPure {
                    yes,
                    no,
                    env,
                    axes,
                    pos,
                    mut out,
                } => {
                    let branch = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing branch"))?;
                    out.extend_from_slice(&branch.coords);
                    if pos + 1 < axes.len() {
                        let target = if axes[pos + 1] == 0 { yes } else { no };
                        stack.push(Frame::IfPure {
                            yes,
                            no,
                            env: env.clone(),
                            axes,
                            pos: pos + 1,
                            out,
                        });
                        stack.push(Frame::Enter(target, env));
                    } else {
                        result = Some(Projection {
                            coords: out,
                            support: 0,
                        });
                    }
                }
                Frame::AppArg {
                    fn_node,
                    arg_cols,
                    fn_has_nat,
                    env,
                } => {
                    let xs = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing app arg"))?
                        .coords;
                    if xs.is_empty() && !fn_has_nat {
                        result = Some(Projection {
                            coords: Vec::new(),
                            support: 0,
                        });
                    } else {
                        stack.push(Frame::AppFn { arg_cols, xs });
                        stack.push(Frame::Enter(fn_node, env));
                    }
                }
                Frame::AppFn { arg_cols, xs } => {
                    let matrix = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing app fn"))?
                        .coords;
                    budget.basis_step((matrix.len() as u64).saturating_mul(xs.len() as u64))?;
                    let mut out = Vec::new();
                    for row in matrix {
                        for &x in &xs {
                            if row % arg_cols == x {
                                out.push(row / arg_cols);
                            }
                        }
                    }
                    result = Some(Projection {
                        coords: out,
                        support: 0,
                    });
                }
                Frame::FunCols {
                    body,
                    binder,
                    cols,
                    j,
                    env,
                    mut entries,
                } => {
                    let rows = result
                        .take()
                        .ok_or_else(|| RumError::lir_violation("missing fun body"))?
                        .coords;
                    for i in rows {
                        entries.push(i * cols + j);
                    }
                    if j + 1 < cols {
                        let mut next_env = env.clone();
                        next_env.insert(
                            CaptureKey::Binder(binder),
                            Projection {
                                coords: vec![j + 1],
                                support: 0,
                            },
                        );
                        stack.push(Frame::FunCols {
                            body,
                            binder,
                            cols,
                            j: j + 1,
                            env,
                            entries,
                        });
                        stack.push(Frame::Enter(body, next_env));
                    } else {
                        result = Some(Projection {
                            coords: entries,
                            support: 0,
                        });
                    }
                }
            }
        } else {
            return result.ok_or_else(|| RumError::lir_violation("empty basis result"));
        }
    }
}

fn must_nodes(
    program: &TypedProgram,
    root: NodeId,
    env: &SmallMap<CaptureKey, ValueRef>,
    shared: &SmallSet<u32>,
    applications: usize,
) -> SmallMap<u32, NodeId> {
    let mut memo: SmallMap<(u32, usize), SmallMap<u32, NodeId>> = SmallMap::new();
    enum Step {
        Visit(NodeId, usize),
        Finish(NodeId, usize),
    }
    let mut todo: Vec<Step> = vec![Step::Visit(root, applications)];
    while let Some(step) = todo.pop() {
        let (nid, pending) = match step {
            Step::Visit(nid, pending) | Step::Finish(nid, pending) => (nid, pending),
        };
        let judgment = (nid.0, pending);
        if memo.contains_key(&judgment) {
            continue;
        }
        let n = &program.nodes[nid.0 as usize];
        let children: Vec<(NodeId, usize)> = if env.contains_key(&CaptureKey::Node(nid.0)) {
            Vec::new()
        } else if n.kind == TirKind::Fun {
            if pending > 0 {
                vec![(n.children[0], pending - 1)]
            } else {
                Vec::new()
            }
        } else if n.kind == TirKind::If {
            vec![
                (n.children[0], 0),
                (n.children[1], pending),
                (n.children[2], pending),
            ]
        } else if n.kind == TirKind::Iter {
            vec![(n.children[0], 0), (n.children[1], 0)]
        } else {
            n.children.iter().map(|&c| (c, 0)).collect()
        };
        match step {
            Step::Visit(_, _) if !children.is_empty() => {
                todo.push(Step::Finish(nid, pending));
                for &(c, args) in children.iter().rev() {
                    todo.push(Step::Visit(c, args));
                }
                continue;
            }
            Step::Visit(_, _) | Step::Finish(_, _) => {}
        }
        let mut nodes_map: SmallMap<u32, NodeId> = SmallMap::new();
        if n.kind == TirKind::If && !children.is_empty() {
            if let Some(cond_m) = memo.get(&(n.children[0].0, 0)) {
                nodes_map.extend(cond_m.iter().map(|(&k, &v)| (k, v)));
            }
            if let (Some(left), Some(right)) = (
                memo.get(&(n.children[1].0, pending)),
                memo.get(&(n.children[2].0, pending)),
            ) {
                for (&k, &v) in left {
                    if right.contains_key(&k) {
                        nodes_map.insert(k, v);
                    }
                }
            }
        } else {
            for (c, args) in children {
                if let Some(cm) = memo.get(&(c.0, args)) {
                    nodes_map.extend(cm.iter().map(|(&k, &v)| (k, v)));
                }
            }
        }
        if n.kind == TirKind::Fun {
            if let Some(b) = n.binder {
                nodes_map.retain(|_, &mut v| {
                    program
                        .ctx_of(program.nodes[v.0 as usize].ctx)
                        .map(|c| c.binary_search(&b).is_err())
                        .unwrap_or(true)
                });
            }
        }
        let n_ty = program.ty_of(n.ty);
        let n_ctx = program.ctx_of(n.ctx).unwrap_or(&[]);
        if !n_ty.map(|t| t.is_fun()).unwrap_or(false)
            && !matches!(
                n.kind,
                TirKind::True | TirKind::False | TirKind::Var | TirKind::Zero | TirKind::Numeral
            )
            && (!n_ctx.is_empty() || shared.contains(&nid.0))
        {
            nodes_map.insert(nid.0, nid);
        }
        memo.insert(judgment, nodes_map);
    }
    memo.remove(&(root.0, applications)).unwrap_or_default()
}

fn captures(
    program: &TypedProgram,
    root: NodeId,
    env: &SmallMap<CaptureKey, ValueRef>,
) -> Vec<CaptureKey> {
    let mut seen: SmallSet<u32> = SmallSet::new();
    let mut keys: Vec<CaptureKey> = Vec::new();
    let mut in_keys: SmallSet<CaptureKey> = SmallSet::new();
    let mut todo = vec![root];
    while let Some(nid) = todo.pop() {
        if !seen.insert(nid.0) {
            continue;
        }
        let nkey = CaptureKey::Node(nid.0);
        if env.contains_key(&nkey) {
            if in_keys.insert(nkey) {
                keys.push(nkey);
            }
            continue;
        }
        let cur = &program.nodes[nid.0 as usize];
        if cur.kind == TirKind::Var {
            if let Some(b) = cur.binder {
                let bkey = CaptureKey::Binder(b);
                if env.contains_key(&bkey) && in_keys.insert(bkey) {
                    keys.push(bkey);
                }
            }
        } else {
            for &c in cur.children.iter().rev() {
                todo.push(c);
            }
        }
    }
    keys
}

struct Scope {
    plan: Vec<Op>,
}

impl Scope {
    fn new() -> Self {
        Self { plan: Vec::new() }
    }

    fn emit(&mut self, budget: &mut Budget, op: Op) -> Result<ValueRef, RumError> {
        budget.emit_op(op, &mut self.plan)
    }

    fn reshape(
        &mut self,
        budget: &mut Budget,
        v: &ValueRef,
        target: Vec<i64>,
    ) -> Result<ValueRef, RumError> {
        if self.plan[v.ref_idx as usize].shape == target {
            return Ok(v.clone());
        }
        self.emit(
            budget,
            Op::simple("Reshape", vec![v.ref_idx], target).with_ty(v.ty.clone()),
        )
    }

    fn apply(
        &mut self,
        budget: &mut Budget,
        fn_v: &ValueRef,
        arg_v: &ValueRef,
    ) -> Result<ValueRef, RumError> {
        let Some((dom, cod)) = fn_v.ty.as_fun() else {
            return Err(RumError::lir_violation("apply non-function"));
        };
        let arg_u = dom.dim()?;
        let res_u = cod.dim()?;
        let arg_dim = i64::try_from(arg_u).map_err(|_| {
            RumError::layout(
                "R0401",
                crate::diag::diag_msg!(
                    "dimension overflow for type {dom}: product {arg_u} exceeds i64"
                ),
                "Factor the type into smaller components.",
            )
        })?;
        let res_dim = i64::try_from(res_u).map_err(|_| {
            RumError::layout(
                "R0401",
                crate::diag::diag_msg!(
                    "dimension overflow for type {cod}: product {res_u} exceeds i64"
                ),
                "Factor the type into smaller components.",
            )
        })?;
        let flat = self.reshape(budget, arg_v, vec![arg_dim])?;
        let out = self.emit(
            budget,
            Op::simple("Einsum", vec![fn_v.ref_idx, flat.ref_idx], vec![res_dim])
                .with_spec("...ij,...j->...i")
                .with_ty(cod.clone()),
        )?;
        self.reshape(budget, &out, cod.shape()?)
    }

    fn apply_pending(
        &mut self,
        budget: &mut Budget,
        mut value: ValueRef,
        pending: &[ValueRef],
    ) -> Result<ValueRef, RumError> {
        for arg in pending {
            value = self.apply(budget, &value, arg)?;
        }
        Ok(value)
    }

    fn closure(
        &mut self,
        program: &TypedProgram,
        budget: &mut Budget,
        nid: NodeId,
        env: &SmallMap<CaptureKey, ValueRef>,
    ) -> Result<ValueRef, RumError> {
        let keys = captures(program, nid, env);
        let base_ty = program
            .ty_of(program.nodes[nid.0 as usize].ty)
            .cloned()
            .unwrap_or(Type::Bool);
        let mut ty = base_ty;
        for k in keys.iter().rev() {
            ty = Type::fun(env[k].ty.clone(), ty);
        }
        let d = ty.dim()?;
        #[cfg(not(kani))]
        let closure_ty = format!("{ty}");
        #[cfg(kani)]
        let closure_ty = "";
        budget.reserve_for(d, "closure", &closure_ty)?;
        let next_buf = budget.dense_buffers.checked_add(d).ok_or_else(|| {
            RumError::layout(
                "R0402",
                crate::diag::diag_msg!(
                    "materialization needs >u64 elements, budget {}; largest buffer {} ({} elems), type {} (closure_buffers)",
                    budget.dense,
                    budget.largest_buffer_name,
                    budget.largest_buffer_elems,
                    closure_ty
                ),
                "Factor the map or raise max_dense_elems.",
            )
        })?;
        budget.reserve_for(next_buf, "closure_buffers", &closure_ty)?;
        budget.dense_buffers = next_buf;
        budget.note_buffer(&format!("closure_{}", budget.buffers.len()), d);

        let mut entries: Vec<(u64, u64)> = Vec::new();
        if d > 0 {
            let dims: Vec<u64> = keys
                .iter()
                .map(|k| env[k].ty.dim())
                .collect::<Result<Vec<_>, _>>()?;
            let mut idx_vec = vec![0u64; keys.len()];
            let mut bound: SmallMap<CaptureKey, Vec<u64>> = SmallMap::new();
            loop {
                bound.clear();
                let mut offset = 0u64;
                let mut stride = 1u64;
                for i in 0..keys.len() {
                    bound.insert(keys[i], vec![idx_vec[i]]);
                    offset += idx_vec[i] * stride;
                    stride *= dims[i];
                }
                let rows = coordinates(program, nid, &bound, budget)?;
                for row in rows {
                    entries.push((row * stride + offset, 1));
                }
                let mut carry = true;
                for i in (0..keys.len()).rev() {
                    if carry {
                        idx_vec[i] += 1;
                        if idx_vec[i] < dims[i] {
                            carry = false;
                        } else {
                            idx_vec[i] = 0;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
        }
        entries.sort_unstable();
        let name = format!("matrix_{}", budget.buffers.len());
        let ty_shape = ty.shape()?;
        budget.buffers.push(Buffer {
            name: name.clone(),
            shape: ty_shape.clone(),
            entries,
        });
        let mut val = self.emit(
            budget,
            Op::simple("ConstTensor", Vec::new(), ty_shape)
                .with_buf(name)
                .with_ty(ty),
        )?;
        for k in &keys {
            val = self.apply(budget, &val, &env[k])?;
        }
        Ok(val)
    }

    fn factors(
        &mut self,
        program: &TypedProgram,
        budget: &mut Budget,
        head: &ValueRef,
        terms: &[NodeId],
        env: &SmallMap<CaptureKey, ValueRef>,
        pending: &[ValueRef],
    ) -> Result<ValueRef, RumError> {
        let mut operands: Vec<ValueRef> = Vec::new();
        let mut factor_entries: Vec<Vec<(u64, Vec<u64>)>> = Vec::new();
        let mut dimensions: Vec<u64> = Vec::new();
        let mut ty = head.ty.clone();

        for &nid in terms {
            let Some((_dom, cod)) = ty.as_fun() else {
                return Err(RumError::lir_violation("invalid factored spine"));
            };
            let nty = program
                .ty_of(program.nodes[nid.0 as usize].ty)
                .cloned()
                .unwrap_or(Type::Bool);
            dimensions.push(nty.dim()?);
            ty = cod.clone();
            let keys = captures(program, nid, env);
            let mut bounds = Vec::with_capacity(keys.len());
            for k in &keys {
                let v = env[k].clone();
                bounds.push(v.ty.dim()?);
                operands.push(v);
            }
            let bound_prod = checked_prod_u64_vec(&bounds)?;
            budget.basis_step(bound_prod)?;
            let mut entries: Vec<(u64, Vec<u64>)> = Vec::new();
            for coords in cartesian_product(&bounds) {
                let mut map = SmallMap::new();
                for (i, &k) in keys.iter().enumerate() {
                    map.insert(k, vec![coords[i]]);
                }
                let cols = coordinates(program, nid, &map, budget)?;
                budget.basis_step(cols.len() as u64)?;
                for col in cols {
                    entries.push((col, coords.clone()));
                }
            }
            factor_entries.push(entries);
        }

        for v in pending {
            let Some((_dom, cod)) = ty.as_fun() else {
                return Err(RumError::lir_violation("invalid factored spine"));
            };
            dimensions.push(v.ty.dim()?);
            ty = cod.clone();
            operands.push(v.clone());
            let sz = v.ty.dim()?;
            budget.basis_step(sz)?;
            let entries: Vec<(u64, Vec<u64>)> = (0..sz).map(|j| (j, vec![j])).collect();
            factor_entries.push(entries);
        }

        let mut combo_count: u64 = 1;
        for f in &factor_entries {
            combo_count = combo_count.saturating_mul(f.len() as u64);
        }
        budget.basis_step(
            combo_count.saturating_mul((factor_entries.len() + operands.len() + 1) as u64),
        )?;

        let mut rows: Vec<Vec<u64>> = Vec::new();
        let entry_lens: Vec<u64> = factor_entries.iter().map(|f| f.len() as u64).collect();
        if entry_lens.iter().all(|&l| l > 0) {
            for pick in cartesian_product(&entry_lens) {
                let mut offset: u64 = 0;
                let mut stride: u64 = 1;
                for i in 1..pick.len() {
                    let j = factor_entries[i][pick[i] as usize].0;
                    offset += j * stride;
                    stride *= dimensions[i];
                }
                let mut row = Vec::with_capacity(2 + operands.len());
                row.push(factor_entries[0][pick[0] as usize].0);
                row.push(offset);
                for i in 0..pick.len() {
                    row.extend_from_slice(&factor_entries[i][pick[i] as usize].1);
                }
                rows.push(row);
            }
        }
        rows.sort();
        let mut args = vec![head.ref_idx];
        args.extend(operands.iter().map(|v| v.ref_idx));
        let spine = factor_entries.len() as i64;
        self.emit(
            budget,
            Op::simple("ContractFactors", args, ty.shape()?)
                .with_ty(ty)
                .with_rows(rows, spine),
        )
    }
}

fn checked_prod_u64_vec(vals: &[u64]) -> Result<u64, RumError> {
    let mut acc: u64 = 1;
    for &v in vals {
        acc = match acc.checked_mul(v) {
            Some(next) => next,
            None => {
                #[cfg(not(kani))]
                let product = (acc as u128) * (v as u128);
                #[cfg(kani)]
                let product = 0u128;
                return Err(RumError::layout(
                    "R0401",
                    crate::diag::diag_msg!(
                        "dimension overflow for dims {vals:?}: product {product} exceeds u64"
                    ),
                    "Factor the type into smaller components.",
                ));
            }
        };
    }
    Ok(acc)
}

fn cartesian_product(bounds: &[u64]) -> impl Iterator<Item = Vec<u64>> + '_ {
    std::iter::successors(
        (!bounds.contains(&0)).then(|| vec![0; bounds.len()]),
        move |row| {
            let mut next = row.clone();
            for (coord, &bound) in next.iter_mut().zip(bounds).rev() {
                *coord += 1;
                if *coord < bound {
                    return Some(next);
                }
                *coord = 0;
            }
            None
        },
    )
}

pub fn lower_raw(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
    max_nat_support: u64,
) -> Result<Layout, RumError> {
    lower_raw_inner(program, max_dense, max_ops, max_nat_support, true)
}

pub fn lower_raw_inner(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
    max_nat_support: u64,
    seal: bool,
) -> Result<Layout, RumError> {
    let normalized = normalize(program, max_ops, max_dense)?;
    let mut budget = Budget::new(
        &normalized,
        max_dense,
        max_ops,
        normalized.shared.iter().copied().collect(),
        max_nat_support,
    )?;

    let mut slots: Vec<Slot> = Vec::new();
    let mut root_args: Vec<ValueRef> = Vec::new();
    let mut scopes: Vec<Scope> = vec![Scope::new()];

    let mut ty = program
        .root_ty()
        .cloned()
        .ok_or_else(|| RumError::lir_violation("missing root type"))?;
    let mut surface = program.root;
    while let Some((dom, cod)) = ty.as_fun() {
        let index = slots.len();
        let surf_node = &program.nodes[surface.0 as usize];
        let name = if surf_node.kind == TirKind::Fun {
            surface = surf_node.children[0];
            surf_node
                .name
                .clone()
                .unwrap_or_else(|| format!("arg{index}"))
        } else {
            format!("arg{index}")
        };
        let s_shape = dom.shape()?;
        slots.push(Slot {
            name,
            ty: dom.clone(),
            shape: s_shape.clone(),
        });
        let arg = scopes[0].emit(
            &mut budget,
            Op::simple("Input", Vec::new(), s_shape)
                .with_slot(index as i64)
                .with_ty(dom.clone()),
        )?;
        root_args.push(arg);
        ty = cod.clone();
    }

    enum IfStage {
        Left {
            right_scope: usize,
            right: NodeId,
            right_env: SmallMap<CaptureKey, ValueRef>,
            right_pending: Vec<ValueRef>,
        },
        Right(Region),
    }

    enum Task {
        Expr {
            scope_idx: usize,
            nid: NodeId,
            env: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
        },
        Succ {
            scope_idx: usize,
        },
        IterCount {
            scope_idx: usize,
            base: NodeId,
            step: NodeId,
            binder: u32,
            node_id: NodeId,
            env: SmallMap<CaptureKey, ValueRef>,
        },
        IterBase {
            scope_idx: usize,
            step: NodeId,
            binder: u32,
            node_id: NodeId,
            num: ValueRef,
            body_scope: usize,
            body_ty: Type,
        },
        IterDone {
            scope_idx: usize,
            node_id: NodeId,
            num: ValueRef,
            initial: ValueRef,
            body_scope: usize,
            state_slot: Slot,
        },
        AppDynamic {
            scope_idx: usize,
            fn_node: NodeId,
            env: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
        },
        AppFactors {
            scope_idx: usize,
            terms: Vec<NodeId>,
            env: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
        },
        AppCaptured {
            scope_idx: usize,
            arg_node: NodeId,
            out_ty: Type,
            env: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
        },
        LambdaDone {
            scope_idx: usize,
            region_scope: usize,
            signature: Vec<Slot>,
            captures_refs: Vec<i64>,
            lam_ty: Type,
        },
        IfSelector {
            scope_idx: usize,
            left: NodeId,
            right: NodeId,
            env: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
        },
        IfEvalCaptures {
            scope_idx: usize,
            selector: ValueRef,
            left: NodeId,
            right: NodeId,
            env: SmallMap<CaptureKey, ValueRef>,
            captures: SmallMap<CaptureKey, ValueRef>,
            pending: Vec<ValueRef>,
            to_eval: Vec<(CaptureKey, NodeId)>,
            waiting_key: Option<CaptureKey>,
        },
        IfBranchDone {
            branch_scope: usize,
            signature: Vec<Slot>,
            stage: IfStage,
            scope_idx: usize,
            selector: ValueRef,
            outer_refs: Vec<i64>,
        },
        ApplyPending {
            scope_idx: usize,
            pending: Vec<ValueRef>,
        },
    }

    let mut tasks = vec![Task::Expr {
        scope_idx: 0,
        nid: normalized.root,
        env: SmallMap::new(),
        pending: root_args,
    }];
    let mut vals: Vec<ValueRef> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            Task::ApplyPending { scope_idx, pending } => {
                let v = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing value"))?;
                vals.push(scopes[scope_idx].apply_pending(&mut budget, v, &pending)?);
            }
            Task::Succ { scope_idx } => {
                let operand = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing succ operand"))?;
                let v = scopes[scope_idx].emit(
                    &mut budget,
                    Op::simple("Shift", vec![operand.ref_idx], vec![-1]).with_ty(Type::Nat),
                )?;
                vals.push(v);
            }
            Task::IterCount {
                scope_idx,
                base,
                step,
                binder,
                node_id,
                env,
            } => {
                let num = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing iter count"))?;
                let body_ty = normalized
                    .ty_of(normalized.nodes[node_id.0 as usize].ty)
                    .cloned()
                    .unwrap_or(Type::Bool);
                let body_scope = scopes.len();
                scopes.push(Scope::new());
                tasks.push(Task::IterBase {
                    scope_idx,
                    step,
                    binder,
                    node_id,
                    num,
                    body_scope,
                    body_ty,
                });
                tasks.push(Task::Expr {
                    scope_idx,
                    nid: base,
                    env,
                    pending: Vec::new(),
                });
            }
            Task::IterBase {
                scope_idx,
                step,
                binder,
                node_id,
                num,
                body_scope,
                body_ty,
            } => {
                let initial = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing iter base"))?;
                let s_shape = body_ty.shape()?;
                let state_slot = Slot {
                    name: "state".to_string(),
                    ty: body_ty.clone(),
                    shape: s_shape.clone(),
                };
                let param = scopes[body_scope].emit(
                    &mut budget,
                    Op::simple("Param", Vec::new(), s_shape)
                        .with_slot(0)
                        .with_ty(body_ty),
                )?;
                let mut step_env = SmallMap::new();
                step_env.insert(CaptureKey::Binder(binder), param);
                tasks.push(Task::IterDone {
                    scope_idx,
                    node_id,
                    num,
                    initial,
                    body_scope,
                    state_slot,
                });
                tasks.push(Task::Expr {
                    scope_idx: body_scope,
                    nid: step,
                    env: step_env,
                    pending: Vec::new(),
                });
            }
            Task::IterDone {
                scope_idx,
                node_id,
                num,
                initial,
                body_scope,
                state_slot,
            } => {
                let res = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing iter step"))?;
                let region = Region {
                    params: vec![state_slot.clone()],
                    plan: std::mem::take(&mut scopes[body_scope].plan),
                    result: res.ref_idx,
                };
                let mut op = Op::simple(
                    "Unfold",
                    vec![num.ref_idx, initial.ref_idx],
                    state_slot.shape,
                )
                .with_ty(state_slot.ty.clone())
                .with_branches(vec![region]);
                if state_slot.ty != Type::Nat {
                    op = with_powers(op, &normalized, node_id, &mut budget)?;
                }
                let v = scopes[scope_idx].emit(&mut budget, op)?;
                vals.push(v);
            }
            Task::AppDynamic {
                scope_idx,
                fn_node,
                env,
                mut pending,
            } => {
                let dynamic = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing app arg"))?;
                pending.insert(0, dynamic);
                tasks.push(Task::Expr {
                    scope_idx,
                    nid: fn_node,
                    env,
                    pending,
                });
            }
            Task::AppFactors {
                scope_idx,
                terms,
                env,
                pending,
            } => {
                let boundary = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing boundary"))?;
                let v = scopes[scope_idx].factors(
                    &normalized,
                    &mut budget,
                    &boundary,
                    &terms,
                    &env,
                    &pending,
                )?;
                vals.push(v);
            }
            Task::AppCaptured {
                scope_idx,
                arg_node,
                out_ty,
                env,
                pending,
            } => {
                let fn_value = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing fn value"))?;
                let keys = captures(&normalized, arg_node, &env);
                let cap_vals: Vec<ValueRef> = keys.iter().map(|k| env[k].clone()).collect();
                let bounds: Vec<u64> = cap_vals
                    .iter()
                    .map(|v| v.ty.dim())
                    .collect::<Result<Vec<_>, _>>()?;
                let pending_dims: Vec<u64> = pending
                    .iter()
                    .map(|v| v.ty.dim())
                    .collect::<Result<Vec<_>, _>>()?;
                let combinations = checked_prod_u64_vec(&pending_dims)?;
                budget.basis_step(combinations)?;
                budget.basis_step(checked_prod_u64_vec(&bounds)?)?;
                let mut rows: Vec<Vec<u64>> = Vec::new();
                if bounds.iter().all(|&b| b > 0) {
                    let curried_all: Vec<_> = cartesian_product(&pending_dims).collect();
                    for assignment in cartesian_product(&bounds) {
                        let mut bindings = SmallMap::new();
                        for (i, &k) in keys.iter().enumerate() {
                            bindings.insert(k, vec![assignment[i]]);
                        }
                        let cols = coordinates(&normalized, arg_node, &bindings, &mut budget)?;
                        budget.basis_step(
                            (cols.len() as u64)
                                .saturating_mul(combinations)
                                .saturating_mul((1 + keys.len() + pending.len()) as u64),
                        )?;
                        for curried in &curried_all {
                            for &col in &cols {
                                let mut row =
                                    Vec::with_capacity(1 + assignment.len() + curried.len());
                                row.push(col);
                                row.extend_from_slice(&assignment);
                                row.extend_from_slice(curried);
                                rows.push(row);
                            }
                        }
                    }
                }
                rows.sort();
                let mut args = vec![fn_value.ref_idx];
                args.extend(cap_vals.iter().map(|v| v.ref_idx));
                args.extend(pending.iter().map(|v| v.ref_idx));
                let v = scopes[scope_idx].emit(
                    &mut budget,
                    Op::simple("ContractCaptured", args, out_ty.shape()?)
                        .with_ty(out_ty)
                        .with_rows(rows, pending.len() as i64),
                )?;
                vals.push(v);
            }
            Task::LambdaDone {
                scope_idx,
                region_scope,
                signature,
                captures_refs,
                lam_ty,
            } => {
                let res = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing lambda body"))?;
                let graph = Region {
                    params: signature,
                    plan: std::mem::take(&mut scopes[region_scope].plan),
                    result: res.ref_idx,
                };
                let v = scopes[scope_idx].emit(
                    &mut budget,
                    Op::simple("LambdaRegion", captures_refs, lam_ty.shape()?)
                        .with_ty(lam_ty)
                        .with_branches(vec![graph]),
                )?;
                vals.push(v);
            }
            Task::IfSelector {
                scope_idx,
                left,
                right,
                env,
                pending,
            } => {
                let selector = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing selector"))?;
                let shared_right =
                    must_nodes(&normalized, right, &env, &budget.shared, pending.len());
                let shared_left =
                    must_nodes(&normalized, left, &env, &budget.shared, pending.len());
                let mut ordered_left: Vec<(u32, NodeId)> = shared_left.into_iter().collect();
                ordered_left.sort_by_key(|&(k, _)| std::cmp::Reverse(k));

                let mut covered: SmallSet<u32> = SmallSet::new();
                let mut descendants: SmallSet<u32> = SmallSet::new();
                let mut to_eval: Vec<(CaptureKey, NodeId)> = Vec::new();
                for (k, node_id) in ordered_left {
                    let nkey = CaptureKey::Node(k);
                    let n_ctx = normalized
                        .ctx_of(normalized.nodes[node_id.0 as usize].ctx)
                        .unwrap_or(&[]);
                    if shared_right.contains_key(&k)
                        && !env.contains_key(&nkey)
                        && !descendants.contains(&k)
                        && n_ctx.iter().all(|b| !covered.contains(b))
                    {
                        to_eval.push((nkey, node_id));
                        for &b in n_ctx {
                            covered.insert(b);
                        }
                        let mut todo = normalized.nodes[node_id.0 as usize].children.clone();
                        while let Some(inner) = todo.pop() {
                            if descendants.insert(inner.0) {
                                todo.extend(
                                    normalized.nodes[inner.0 as usize].children.iter().copied(),
                                );
                            }
                        }
                    }
                }
                to_eval.reverse();
                tasks.push(Task::IfEvalCaptures {
                    scope_idx,
                    selector,
                    left,
                    right,
                    captures: env.clone(),
                    env,
                    pending,
                    to_eval,
                    waiting_key: None,
                });
            }
            Task::IfEvalCaptures {
                scope_idx,
                selector,
                left,
                right,
                env,
                captures: mut captures_map,
                pending,
                mut to_eval,
                waiting_key,
            } => {
                if let Some(k) = waiting_key {
                    let val = vals
                        .pop()
                        .ok_or_else(|| RumError::lir_violation("missing shared capture"))?;
                    captures_map.insert(k, val);
                }
                if let Some((next_k, next_node)) = to_eval.pop() {
                    tasks.push(Task::IfEvalCaptures {
                        scope_idx,
                        selector,
                        left,
                        right,
                        env: env.clone(),
                        captures: captures_map,
                        pending,
                        to_eval,
                        waiting_key: Some(next_k),
                    });
                    tasks.push(Task::Expr {
                        scope_idx,
                        nid: next_node,
                        env,
                        pending: Vec::new(),
                    });
                    continue;
                }
                let keys = captures(&normalized, left, &captures_map);
                let mut outer: Vec<ValueRef> =
                    keys.iter().map(|k| captures_map[k].clone()).collect();
                outer.extend(pending.iter().cloned());
                let outer_refs: Vec<i64> = outer.iter().map(|v| v.ref_idx).collect();
                let signature: Vec<Slot> = outer
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        Ok(Slot {
                            name: format!("p{i}"),
                            ty: v.ty.clone(),
                            shape: v.ty.shape()?,
                        })
                    })
                    .collect::<Result<Vec<_>, RumError>>()?;

                let mut branch_args = |scope: &mut Scope| -> Result<_, RumError> {
                    let mut args = Vec::with_capacity(signature.len());
                    for (i, s) in signature.iter().enumerate() {
                        args.push(
                            scope.emit(
                                &mut budget,
                                Op::simple("Param", Vec::new(), s.shape.clone())
                                    .with_slot(i as i64)
                                    .with_ty(s.ty.clone()),
                            )?,
                        );
                    }
                    let local = keys.iter().copied().zip(args.iter().cloned()).collect();
                    Ok((local, args.split_off(keys.len())))
                };
                let left_scope = scopes.len();
                scopes.push(Scope::new());
                let (left_local, left_pending) = branch_args(&mut scopes[left_scope])?;
                let right_scope = scopes.len();
                scopes.push(Scope::new());
                let (right_env, right_pending) = branch_args(&mut scopes[right_scope])?;
                tasks.push(Task::IfBranchDone {
                    branch_scope: left_scope,
                    signature,
                    stage: IfStage::Left {
                        right_scope,
                        right,
                        right_env,
                        right_pending,
                    },
                    scope_idx,
                    selector,
                    outer_refs,
                });
                tasks.push(Task::Expr {
                    scope_idx: left_scope,
                    nid: left,
                    env: left_local,
                    pending: left_pending,
                });
            }
            Task::IfBranchDone {
                branch_scope,
                signature,
                stage,
                scope_idx,
                selector,
                outer_refs,
            } => {
                let answer = vals
                    .pop()
                    .ok_or_else(|| RumError::lir_violation("missing branch answer"))?;
                let region = Region {
                    params: signature,
                    plan: std::mem::take(&mut scopes[branch_scope].plan),
                    result: answer.ref_idx,
                };
                match stage {
                    IfStage::Left {
                        right_scope,
                        right,
                        right_env,
                        right_pending,
                    } => {
                        tasks.push(Task::IfBranchDone {
                            branch_scope: right_scope,
                            signature: region.params.clone(),
                            stage: IfStage::Right(region),
                            scope_idx,
                            selector,
                            outer_refs,
                        });
                        tasks.push(Task::Expr {
                            scope_idx: right_scope,
                            nid: right,
                            env: right_env,
                            pending: right_pending,
                        });
                    }
                    IfStage::Right(left_region) => {
                        let mut args = vec![selector.ref_idx];
                        args.extend(outer_refs);
                        let v = scopes[scope_idx].emit(
                            &mut budget,
                            Op::simple("IfRegion", args, answer.ty.shape()?)
                                .with_ty(answer.ty)
                                .with_branches(vec![left_region, region]),
                        )?;
                        vals.push(v);
                    }
                }
            }
            Task::Expr {
                scope_idx,
                nid,
                env,
                mut pending,
            } => {
                let node = &normalized.nodes[nid.0 as usize];
                let n_ty = normalized
                    .ty_of(node.ty)
                    .cloned()
                    .ok_or_else(|| RumError::lir_violation("missing node type"))?;

                if let Some(val) = env.get(&CaptureKey::Node(nid.0)).cloned() {
                    vals.push(scopes[scope_idx].apply_pending(&mut budget, val, &pending)?);
                    continue;
                }

                match node.kind {
                    TirKind::Var => {
                        let b = node
                            .binder
                            .ok_or_else(|| RumError::lir_violation("missing binder"))?;
                        let v = env.get(&CaptureKey::Binder(b)).cloned().ok_or_else(|| {
                            RumError::lir_violation("unbound var during lowering")
                        })?;
                        vals.push(scopes[scope_idx].apply_pending(&mut budget, v, &pending)?);
                    }
                    TirKind::Extern => {
                        let name = node.name.as_deref().unwrap_or("");
                        let index = *budget
                            .holes
                            .get(name)
                            .ok_or_else(|| RumError::lir_violation("unknown extern"))?;
                        let Some((domain, codomain)) = n_ty.as_fun() else {
                            return Err(RumError::lir_violation("extern not a function"));
                        };
                        let v = if !pending.is_empty() {
                            let first = pending.remove(0);
                            scopes[scope_idx].emit(
                                &mut budget,
                                Op::simple("Hole", vec![first.ref_idx], codomain.shape()?)
                                    .with_slot(index)
                                    .with_ty(codomain.clone()),
                            )?
                        } else {
                            let param = Slot {
                                name: "arg".to_string(),
                                ty: domain.clone(),
                                shape: domain.shape()?,
                            };
                            let child_idx = scopes.len();
                            scopes.push(Scope::new());
                            let x = scopes[child_idx].emit(
                                &mut budget,
                                Op::simple("Param", Vec::new(), param.shape.clone())
                                    .with_slot(0)
                                    .with_ty(domain.clone()),
                            )?;
                            let y = scopes[child_idx].emit(
                                &mut budget,
                                Op::simple("Hole", vec![x.ref_idx], codomain.shape()?)
                                    .with_slot(index)
                                    .with_ty(codomain.clone()),
                            )?;
                            let graph = Region {
                                params: vec![param],
                                plan: std::mem::take(&mut scopes[child_idx].plan),
                                result: y.ref_idx,
                            };
                            scopes[scope_idx].emit(
                                &mut budget,
                                Op::simple("LambdaRegion", Vec::new(), n_ty.shape()?)
                                    .with_ty(n_ty)
                                    .with_branches(vec![graph]),
                            )?
                        };
                        vals.push(scopes[scope_idx].apply_pending(&mut budget, v, &pending)?);
                    }
                    TirKind::True | TirKind::False => {
                        let idx = if node.kind == TirKind::True { 0 } else { 1 };
                        let v = scopes[scope_idx].emit(
                            &mut budget,
                            Op::simple("Basis", Vec::new(), vec![2])
                                .with_index(idx)
                                .with_ty(Type::Bool),
                        )?;
                        vals.push(scopes[scope_idx].apply_pending(&mut budget, v, &pending)?);
                    }
                    TirKind::Zero | TirKind::Numeral => {
                        let (idx, _) = natural_index(node, &budget)?;
                        let v = scopes[scope_idx].emit(
                            &mut budget,
                            Op::simple("Basis", Vec::new(), vec![-1])
                                .with_index(idx as i64)
                                .with_ty(Type::Nat),
                        )?;
                        vals.push(v);
                    }
                    TirKind::Succ => {
                        tasks.push(Task::Succ { scope_idx });
                        tasks.push(Task::Expr {
                            scope_idx,
                            nid: node.children[0],
                            env,
                            pending: Vec::new(),
                        });
                    }
                    TirKind::Iter => {
                        let count = node.children[0];
                        let base = node.children[1];
                        let step = node.children[2];
                        let b = node
                            .binder
                            .ok_or_else(|| RumError::lir_violation("missing iter binder"))?;
                        if !pending.is_empty() {
                            tasks.push(Task::ApplyPending { scope_idx, pending });
                        }
                        tasks.push(Task::IterCount {
                            scope_idx,
                            base,
                            step,
                            binder: b,
                            node_id: nid,
                            env: env.clone(),
                        });
                        tasks.push(Task::Expr {
                            scope_idx,
                            nid: count,
                            env,
                            pending: Vec::new(),
                        });
                    }
                    TirKind::App => {
                        let fn_node = node.children[0];
                        let arg_node = node.children[1];
                        let mut out_ty = n_ty.clone();
                        for pv in &pending {
                            let Some((_, cod)) = out_ty.as_fun() else {
                                return Err(RumError::lir_violation("invalid pending app"));
                            };
                            let _ = pv;
                            out_ty = cod.clone();
                        }
                        let mut terms = vec![arg_node];
                        let mut head = fn_node;
                        while normalized.nodes[head.0 as usize].kind == TirKind::App
                            && !env.contains_key(&CaptureKey::Node(head.0))
                        {
                            let h = &normalized.nodes[head.0 as usize];
                            terms.push(h.children[1]);
                            head = h.children[0];
                        }
                        let arg_has_nat_cap = captures(&normalized, arg_node, &env)
                            .iter()
                            .any(|k| env[k].ty == Type::Nat);
                        let dynamic = budget.external.get(&nid.0).copied().unwrap_or(false)
                            || arg_has_nat_cap;
                        let factored = if dynamic {
                            false
                        } else {
                            let head_node = &normalized.nodes[head.0 as usize];
                            let any_tail_nat = terms[1..].iter().any(|&t| {
                                captures(&normalized, t, &env)
                                    .iter()
                                    .any(|k| env[k].ty == Type::Nat)
                            });
                            let any_fun_nonvar = terms.iter().any(|&t| {
                                let tn = &normalized.nodes[t.0 as usize];
                                normalized
                                    .ty_of(tn.ty)
                                    .map(|ty| ty.is_fun())
                                    .unwrap_or(false)
                                    && tn.kind != TirKind::Var
                            });
                            !out_ty.is_fun()
                                && (head_node.kind == TirKind::Var
                                    || env.contains_key(&CaptureKey::Node(head.0)))
                                && !any_tail_nat
                                && any_fun_nonvar
                        };
                        let captured = !factored && !dynamic && {
                            let arg_n = &normalized.nodes[arg_node.0 as usize];
                            normalized
                                .ty_of(arg_n.ty)
                                .map(|t| t.is_fun())
                                .unwrap_or(false)
                                && arg_n.kind != TirKind::Var
                                && !out_ty.is_fun()
                        };
                        let (task, next) = if factored {
                            terms.reverse();
                            (
                                Task::AppFactors {
                                    scope_idx,
                                    terms,
                                    env: env.clone(),
                                    pending,
                                },
                                head,
                            )
                        } else if captured {
                            (
                                Task::AppCaptured {
                                    scope_idx,
                                    arg_node,
                                    out_ty,
                                    env: env.clone(),
                                    pending,
                                },
                                fn_node,
                            )
                        } else {
                            (
                                Task::AppDynamic {
                                    scope_idx,
                                    fn_node,
                                    env: env.clone(),
                                    pending,
                                },
                                arg_node,
                            )
                        };
                        tasks.push(task);
                        tasks.push(Task::Expr {
                            scope_idx,
                            nid: next,
                            env,
                            pending: Vec::new(),
                        });
                    }
                    TirKind::Fun => {
                        let body = node.children[0];
                        let b = node
                            .binder
                            .ok_or_else(|| RumError::lir_violation("missing fun binder"))?;
                        if pending.is_empty() {
                            let body_n = &normalized.nodes[body.0 as usize];
                            if body_n.kind == TirKind::App {
                                let f = body_n.children[0];
                                let x = body_n.children[1];
                                let xn = &normalized.nodes[x.0 as usize];
                                let f_ctx = normalized
                                    .ctx_of(normalized.nodes[f.0 as usize].ctx)
                                    .unwrap_or(&[]);
                                if xn.kind == TirKind::Var
                                    && xn.binder == Some(b)
                                    && f_ctx.binary_search(&b).is_err()
                                {
                                    tasks.push(Task::Expr {
                                        scope_idx,
                                        nid: f,
                                        env,
                                        pending: Vec::new(),
                                    });
                                    continue;
                                }
                            }
                            let keys = captures(&normalized, nid, &env);
                            let is_ext = budget.external.get(&nid.0).copied().unwrap_or(false);
                            let any_nat = keys.iter().any(|k| env[k].ty == Type::Nat);
                            if is_ext || any_nat {
                                let Some((dom, _)) = n_ty.as_fun() else {
                                    return Err(RumError::lir_violation("expected fun type"));
                                };
                                let result_shape = n_ty.shape()?;
                                budget.reserve(checked_prod_u64(&result_shape)?)?;
                                let mut signature: Vec<Slot> = keys
                                    .iter()
                                    .enumerate()
                                    .map(|(i, k)| {
                                        Ok(Slot {
                                            name: format!("p{i}"),
                                            ty: env[k].ty.clone(),
                                            shape: env[k].ty.shape()?,
                                        })
                                    })
                                    .collect::<Result<Vec<_>, RumError>>()?;
                                signature.push(Slot {
                                    name: "arg".to_string(),
                                    ty: dom.clone(),
                                    shape: dom.shape()?,
                                });
                                let region_scope = scopes.len();
                                scopes.push(Scope::new());
                                let mut bindings = SmallMap::new();
                                for (i, s) in signature.iter().enumerate() {
                                    let p = scopes[region_scope].emit(
                                        &mut budget,
                                        Op::simple("Param", Vec::new(), s.shape.clone())
                                            .with_slot(i as i64)
                                            .with_ty(s.ty.clone()),
                                    )?;
                                    let key = if i < keys.len() {
                                        keys[i]
                                    } else {
                                        CaptureKey::Binder(b)
                                    };
                                    bindings.insert(key, p);
                                }
                                let captures_refs: Vec<i64> =
                                    keys.iter().map(|k| env[k].ref_idx).collect();
                                tasks.push(Task::LambdaDone {
                                    scope_idx,
                                    region_scope,
                                    signature,
                                    captures_refs,
                                    lam_ty: n_ty,
                                });
                                tasks.push(Task::Expr {
                                    scope_idx: region_scope,
                                    nid: body,
                                    env: bindings,
                                    pending: Vec::new(),
                                });
                            } else {
                                let v = scopes[scope_idx].closure(
                                    &normalized,
                                    &mut budget,
                                    nid,
                                    &env,
                                )?;
                                vals.push(v);
                            }
                        } else {
                            let first = pending.remove(0);
                            let mut next_env = env;
                            next_env.insert(CaptureKey::Binder(b), first);
                            tasks.push(Task::Expr {
                                scope_idx,
                                nid: body,
                                env: next_env,
                                pending,
                            });
                        }
                    }
                    TirKind::If => {
                        let cond = node.children[0];
                        let left = node.children[1];
                        let right = node.children[2];
                        tasks.push(Task::IfSelector {
                            scope_idx,
                            left,
                            right,
                            env: env.clone(),
                            pending,
                        });
                        tasks.push(Task::Expr {
                            scope_idx,
                            nid: cond,
                            env,
                            pending: Vec::new(),
                        });
                    }
                }
            }
        }
    }

    let out = vals
        .pop()
        .ok_or_else(|| RumError::lir_violation("missing lowered output"))?;
    let out_shape = ty.shape()?;
    scopes[0].emit(
        &mut budget,
        Op::simple("Output", vec![out.ref_idx], out_shape.clone()).with_ty(ty.clone()),
    )?;
    let mut plan = std::mem::take(&mut scopes[0].plan);
    literal_weights(&mut budget, &normalized, &mut plan)?;
    let raw = Layout {
        version: RUM_IR_VERSION,
        inputs: slots,
        output: Slot {
            name: "result".to_string(),
            ty,
            shape: out_shape,
        },
        buffers: budget.buffers,
        plan,
        holes: program.externs.clone(),
        hash: String::new(),
        nat_output_support: None,
    };
    if seal {
        seal_and_verify_lower(raw)
    } else {
        verify_lir_unsealed(&raw)?;
        Ok(raw)
    }
}

#[cfg(not(kani))]
fn seal_and_verify_lower(raw: Layout) -> Result<Layout, RumError> {
    let raw = raw.seal()?;
    verify_lir(&raw)?;
    Ok(raw)
}

#[cfg(kani)]
use crate::kani_support::seal_and_verify_lower;

fn count_bool_basis(plan: &[Op]) -> u64 {
    let mut count: u64 = 0;
    for op in plan {
        if op.tag == "Basis" && op.ty.as_ref() == Some(&Type::Bool) {
            count = count.saturating_add(1);
        }
        for b in &op.branches {
            count = count.saturating_add(count_bool_basis(&b.plan));
        }
    }
    count
}

fn literal_weights(
    budget: &mut Budget,
    program: &TypedProgram,
    root: &mut [Op],
) -> Result<(), RumError> {
    if budget.has_nat(program, program.root)? {
        return Ok(());
    }
    let count = count_bool_basis(root);
    if count == 0 || budget.dense_buffers.saturating_add(count.saturating_mul(2)) > budget.dense {
        return Ok(());
    }
    // Collect scope paths in BFS order, then convert in reverse order to match
    // deterministic buffer numbering across nested regions.
    let mut paths: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut queue: std::collections::VecDeque<Vec<(usize, usize)>> =
        std::collections::VecDeque::from([Vec::new()]);
    while let Some(p) = queue.pop_front() {
        let scope = get_scope_ref(root, &p);
        for (oi, op) in scope.iter().enumerate() {
            for bi in 0..op.branches.len() {
                let mut child = p.clone();
                child.push((oi, bi));
                queue.push_back(child);
            }
        }
        paths.push(p);
    }
    for p in paths.into_iter().rev() {
        let scope = get_scope_mut(root, &p);
        for op in scope.iter_mut() {
            if op.tag == "Basis" && op.ty.as_ref() == Some(&Type::Bool) {
                let name = format!("literal_{}", budget.buffers.len());
                budget.note_buffer(&name, 2);
                budget.buffers.push(Buffer {
                    name: name.clone(),
                    shape: op.shape.clone(),
                    entries: vec![(op.index as u64, 1)],
                });
                *op = Op::simple("ConstTensor", Vec::new(), op.shape.clone())
                    .with_buf(name)
                    .with_ty(Type::Bool);
            }
        }
    }
    Ok(())
}

fn get_scope_ref<'a>(root: &'a [Op], path: &[(usize, usize)]) -> &'a [Op] {
    let mut cur = root;
    for &(oi, bi) in path {
        cur = &cur[oi].branches[bi].plan;
    }
    cur
}

fn get_scope_mut<'a>(root: &'a mut [Op], path: &[(usize, usize)]) -> &'a mut [Op] {
    let mut cur = root;
    for &(oi, bi) in path {
        cur = &mut cur[oi].branches[bi].plan;
    }
    cur
}

/// Pure-Boolean wire contraction lowering matching Python's `lir.make_layout` fast path.
pub fn make_bool_layout(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
) -> Result<Layout, RumError> {
    make_bool_layout_inner(program, max_dense, max_ops, true)
}

pub fn make_bool_layout_inner(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
    seal: bool,
) -> Result<Layout, RumError> {
    let mut ops: Vec<Op> = Vec::new();
    let mut inputs: Vec<Slot> = Vec::new();
    let mut buffers: Vec<Buffer> = Vec::new();
    let mut parents: Vec<usize> = Vec::new();
    let mut factors: Vec<(i64, Vec<usize>)> = Vec::new();

    #[cfg(not(kani))]
    let root_ty_desc = program
        .root_ty()
        .map(|t| format!("{t}"))
        .unwrap_or_else(|| "Bool".to_string());
    #[cfg(kani)]
    let root_ty_desc = "Bool";
    let mut largest_buf_name = "none";
    let mut largest_buf_elems: u64 = 0;

    let budget_check = |n: u64| -> Result<(), RumError> {
        if n > max_ops {
            return Err(RumError::layout_with_span(
                "R0405",
                crate::diag::diag_msg!(
                    "{} needs at least {n} operations, budget {max_ops}",
                    program.name
                ),
                program.nodes[program.root.0 as usize].span.clone(),
                "Pass a function input or raise max_plan_ops.",
            ));
        }
        Ok(())
    };

    let emit = |op: Op,
                ops: &mut Vec<Op>,
                largest_name: &str,
                largest_elems: u64|
     -> Result<i64, RumError> {
        budget_check((ops.len() + 1) as u64)?;
        if !matches!(op.tag.as_str(), "Input" | "Output" | "Reshape") {
            let elems = checked_prod_u64(&op.shape)?;
            if elems > max_dense {
                return Err(RumError::layout(
                    "R0402",
                    crate::diag::diag_msg!(
                        "{} {} needs {elems} elements, budget {max_dense}; largest buffer {largest_name} ({largest_elems} elems), type {root_ty_desc}",
                        op.tag,
                        format_shape(&op.shape)
                    ),
                    "Raise max_dense_elems or factor the map.",
                ));
            }
        }
        let id = ops.len() as i64;
        ops.push(op);
        Ok(id)
    };

    let fresh = |n: usize, parents: &mut Vec<usize>| -> Vec<usize> {
        let first = parents.len();
        for i in first..first + n {
            parents.push(i);
        }
        (first..first + n).collect()
    };

    let find = |mut x: usize, parents: &mut [usize]| -> usize {
        for _ in 0..parents.len() {
            let p = parents[x];
            if p == x {
                return x;
            }
            parents[x] = parents[p];
            x = p;
        }
        x
    };

    let join = |a: usize, b: usize, parents: &mut [usize]| -> Result<(), RumError> {
        let left = find(a, parents);
        let right = find(b, parents);
        if left == right {
            return Err(RumError::lir_violation("cyclic wire"));
        }
        parents[left] = right;
        Ok(())
    };

    let mut ty = program
        .root_ty()
        .cloned()
        .ok_or_else(|| RumError::lir_violation("missing root type"))?;
    let mut surface = program.root;
    let mut bundles: Vec<Vec<usize>> = Vec::new();
    while let Some((dom, cod)) = ty.as_fun() {
        let slot = inputs.len();
        let surf_node = &program.nodes[surface.0 as usize];
        let name = if surf_node.kind == TirKind::Fun {
            surface = surf_node.children[0];
            surf_node
                .name
                .clone()
                .unwrap_or_else(|| format!("arg{slot}"))
        } else {
            format!("arg{slot}")
        };
        let dims = dom.shape()?;
        inputs.push(Slot {
            name,
            ty: dom.clone(),
            shape: dims.clone(),
        });
        let mut r = emit(
            Op::simple("Input", Vec::new(), dims.clone()).with_slot(slot as i64),
            &mut ops,
            largest_buf_name,
            largest_buf_elems,
        )?;
        let bundle = fresh(dom.width(), &mut parents);
        let target_dims = vec![2i64; bundle.len()];
        if dims != target_dims {
            r = emit(
                Op::simple("Reshape", vec![r], target_dims),
                &mut ops,
                largest_buf_name,
                largest_buf_elems,
            )?;
        }
        factors.push((r, bundle.clone()));
        bundles.push(bundle);
        ty = cod.clone();
    }

    let result_wire = fresh(1, &mut parents);
    let mut ports = result_wire.clone();
    for b in bundles.into_iter().rev() {
        ports.extend(b);
    }

    let mut env: SmallMap<u32, Vec<usize>> = SmallMap::new();
    let mut tasks: Vec<(NodeId, Vec<usize>)> = vec![(program.root, ports)];
    let mut seen: u64 = 0;
    while let Some((nid, cur_ports)) = tasks.pop() {
        seen = seen.saturating_add(1);
        budget_check(seen)?;
        let node = &program.nodes[nid.0 as usize];
        match node.kind {
            TirKind::Fun => {
                let nty = program
                    .ty_of(node.ty)
                    .and_then(|t| t.as_fun())
                    .map(|(a, _)| a.width())
                    .ok_or_else(|| RumError::lir_violation("missing fun arg"))?;
                let b = node
                    .binder
                    .ok_or_else(|| RumError::lir_violation("missing binder"))?;
                let split = cur_ports.len() - nty;
                env.insert(b, cur_ports[split..].to_vec());
                tasks.push((node.children[0], cur_ports[..split].to_vec()));
            }
            TirKind::Var => {
                let b = node
                    .binder
                    .ok_or_else(|| RumError::lir_violation("missing binder"))?;
                let bound = &env[&b];
                for (&a, &bp) in bound.iter().zip(cur_ports.iter()) {
                    join(a, bp, &mut parents)?;
                }
            }
            TirKind::App => {
                let fn_id = node.children[0];
                let arg_id = node.children[1];
                let arg_w = program
                    .ty_of(program.nodes[arg_id.0 as usize].ty)
                    .map(|t| t.width())
                    .unwrap_or(1);
                let shared = fresh(arg_w, &mut parents);
                let mut fn_ports = cur_ports;
                fn_ports.extend_from_slice(&shared);
                tasks.push((arg_id, shared));
                tasks.push((fn_id, fn_ports));
            }
            _ => {
                let index = if node.kind == TirKind::True { 0 } else { 1 };
                let r = if inputs.is_empty() {
                    buffers.push(Buffer {
                        name: "literal".to_string(),
                        shape: vec![2],
                        entries: vec![(index, 1)],
                    });
                    if 2 >= largest_buf_elems {
                        largest_buf_name = "literal";
                        largest_buf_elems = 2;
                    }
                    emit(
                        Op::simple("ConstTensor", Vec::new(), vec![2]).with_buf("literal"),
                        &mut ops,
                        largest_buf_name,
                        largest_buf_elems,
                    )?
                } else {
                    emit(
                        Op::simple("Basis", Vec::new(), vec![2]).with_index(index as i64),
                        &mut ops,
                        largest_buf_name,
                        largest_buf_elems,
                    )?
                };
                factors.push((r, cur_ports));
            }
        }
    }

    const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

    let contract = |items: &[(i64, Vec<usize>)],
                    ops: &mut Vec<Op>,
                    largest_name: &str,
                    largest_elems: u64|
     -> Result<(i64, Vec<usize>), RumError> {
        let mut counts: SmallMap<usize, usize> = SmallMap::new();
        let mut order: Vec<usize> = Vec::new();
        for (_, wires) in items {
            for &k in wires {
                let entry = counts.get_or_insert_with(k, || {
                    order.push(k);
                    0
                });
                *entry += 1;
            }
        }
        if order.len() > LETTERS.len() {
            let needed: u128 = 1u128 << order.len().min(127);
            return Err(RumError::layout(
                    "R0402",
                    crate::diag::diag_msg!(
                        "einsum fusion needs {needed} elements ({} contraction labels exceed 52), budget {max_dense}; largest buffer {largest_name} ({largest_elems} elems), type {root_ty_desc}",
                        order.len()
                    ),
                    "Factor the map into smaller functions or raise max_dense_elems.",
                ));
        }
        let mut labels: SmallMap<usize, char> = SmallMap::new();
        for (i, &k) in order.iter().enumerate() {
            labels.insert(k, LETTERS[i] as char);
        }
        let out_wires: Vec<usize> = order.into_iter().filter(|k| counts[k] == 1).collect();
        let out_elems = 1u64.checked_shl(out_wires.len() as u32).ok_or_else(|| {
            RumError::layout(
                "R0401",
                crate::diag::diag_msg!(
                    "dimension overflow for type {root_ty_desc}: einsum output has {} Bool axes",
                    out_wires.len()
                ),
                "Factor the map into smaller functions.",
            )
        })?;
        if out_elems > max_dense {
            return Err(RumError::layout(
                    "R0402",
                    crate::diag::diag_msg!(
                        "einsum fusion needs {out_elems} elements, budget {max_dense}; largest buffer {largest_name} ({largest_elems} elems), type {root_ty_desc}"
                    ),
                    "Raise max_dense_elems or factor the map.",
                ));
        }
        let lhs = items
            .iter()
            .map(|(_, ws)| {
                let mut s = String::from("...");
                for k in ws {
                    s.push(labels[k]);
                }
                s
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut rhs = String::from("...");
        for k in &out_wires {
            rhs.push(labels[k]);
        }
        let spec = format!("{lhs}->{rhs}");
        let args: Vec<i64> = items.iter().map(|&(r, _)| r).collect();
        let out_shape = vec![2i64; out_wires.len()];
        let r = emit(
            Op::simple("Einsum", args, out_shape).with_spec(spec),
            ops,
            largest_name,
            largest_elems,
        )?;
        Ok((r, out_wires))
    };

    let mut active: SmallMap<i64, Vec<usize>> = SmallMap::new();
    let mut active_order: Vec<i64> = Vec::new();
    for (r, p) in factors {
        let wires: Vec<usize> = p.into_iter().map(|w| find(w, &mut parents)).collect();
        let uniq: SmallSet<usize> = wires.iter().copied().collect();
        let (final_r, final_w) = if uniq.len() != wires.len() {
            contract(&[(r, wires)], &mut ops, largest_buf_name, largest_buf_elems)?
        } else {
            (r, wires)
        };
        active_order.push(final_r);
        active.insert(final_r, final_w);
    }

    while active.len() > 1 {
        let mut edges: SmallMap<usize, i64> = SmallMap::new();
        let mut pairs: SmallMap<(i64, i64), usize> = SmallMap::new();
        let mut pair_order: Vec<(i64, i64)> = Vec::new();
        for &r in &active_order {
            if let Some(wires) = active.get(&r) {
                for &k in wires {
                    if let Some(&prev) = edges.get(&k) {
                        let pair = (prev, r);
                        let e = pairs.get_or_insert_with(pair, || {
                            pair_order.push(pair);
                            0
                        });
                        *e += 1;
                    } else {
                        edges.insert(k, r);
                    }
                }
            }
        }
        if pair_order.is_empty() {
            return Err(RumError::lir_violation("disconnected tensor graph"));
        }
        let best = pair_order
            .into_iter()
            .min_by_key(|&p| {
                (active[&p.0].len() + active[&p.1].len()) as isize - 2 * pairs[&p] as isize
            })
            .ok_or_else(|| RumError::lir_violation("disconnected tensor graph"))?;
        let w0 = active.remove(&best.0).unwrap_or_default();
        let w1 = active.remove(&best.1).unwrap_or_default();
        let (new_r, new_w) = contract(
            &[(best.0, w0), (best.1, w1)],
            &mut ops,
            largest_buf_name,
            largest_buf_elems,
        )?;
        active_order.retain(|&x| x != best.0 && x != best.1);
        active_order.push(new_r);
        active.insert(new_r, new_w);
    }

    let (&final_r, final_w) = active
        .iter()
        .next()
        .ok_or_else(|| RumError::lir_violation("empty tensor graph"))?;
    let expected_wire = find(result_wire[0], &mut parents);
    if final_w.as_slice() != [expected_wire] {
        return Err(RumError::lir_violation("unexpected free axes"));
    }
    emit(
        Op::simple("Output", vec![final_r], vec![2]),
        &mut ops,
        largest_buf_name,
        largest_buf_elems,
    )?;
    let raw = Layout {
        version: RUM_IR_VERSION,
        inputs,
        output: Slot {
            name: "result".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers,
        plan: ops,
        holes: Vec::new(),
        hash: String::new(),
        nat_output_support: None,
    };
    if seal {
        seal_and_verify_lower(raw)
    } else {
        verify_lir_unsealed(&raw)?;
        Ok(raw)
    }
}

fn format_shape(shape: &[i64]) -> String {
    match shape {
        [] => "()".to_string(),
        [x] => format!("({x},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

pub fn lower_regions_and_finish(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
    max_nat_support: u64,
) -> Result<Layout, RumError> {
    lower_regions_and_finish_inner(program, max_dense, max_ops, max_nat_support, true)
}

pub fn lower_regions_and_finish_inner(
    program: &TypedProgram,
    max_dense: u64,
    max_ops: u64,
    max_nat_support: u64,
    seal: bool,
) -> Result<Layout, RumError> {
    let exposed;
    let prog = if program.externs.is_empty() {
        program
    } else {
        exposed = expose_inputs(program)?;
        &exposed
    };
    let raw = lower_raw_inner(prog, max_dense, max_ops, max_nat_support, seal)?;
    finish_inner(raw, max_nat_support, max_dense, max_ops, seal)
}
