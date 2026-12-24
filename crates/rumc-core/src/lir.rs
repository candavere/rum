use crate::ast::HoleSpec;
use crate::diag::RumError;
#[cfg(not(kani))]
use crate::hash::layout_hash;
use crate::lexer::is_identifier;
use crate::smallmap::{SmallMap, SmallSet};
use crate::types::{checked_prod_u64, Type};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt::Write;

pub const RUM_IR_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Slot {
    pub name: String,
    pub ty: Type,
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Buffer {
    pub name: String,
    pub shape: Vec<i64>,
    pub entries: Vec<(u64, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Region {
    pub params: Vec<Slot>,
    pub plan: Vec<Op>,
    pub result: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Op {
    pub tag: String,
    pub args: Vec<i64>,
    pub shape: Vec<i64>,
    pub slot: i64,
    pub index: i64,
    pub buf: String,
    pub spec: String,
    pub ty: Option<Type>,
    pub branches: Vec<Region>,
    pub columns: Vec<u64>,
    pub rows: Vec<Vec<u64>>,
    pub spine: i64,
    pub cycle: i64,
}

impl Op {
    pub fn simple(tag: impl Into<String>, args: Vec<i64>, shape: Vec<i64>) -> Self {
        Self {
            tag: tag.into(),
            args,
            shape,
            slot: -1,
            index: -1,
            buf: String::new(),
            spec: String::new(),
            ty: None,
            branches: Vec::new(),
            columns: Vec::new(),
            rows: Vec::new(),
            spine: 0,
            cycle: -1,
        }
    }

    pub fn with_ty(mut self, ty: Type) -> Self {
        self.ty = Some(ty);
        self
    }

    pub fn with_slot(mut self, slot: i64) -> Self {
        self.slot = slot;
        self
    }

    pub fn with_index(mut self, index: i64) -> Self {
        self.index = index;
        self
    }

    pub fn with_buf(mut self, buf: impl Into<String>) -> Self {
        self.buf = buf.into();
        self
    }

    pub fn with_spec(mut self, spec: impl Into<String>) -> Self {
        self.spec = spec.into();
        self
    }

    pub fn with_branches(mut self, branches: Vec<Region>) -> Self {
        self.branches = branches;
        self
    }

    pub fn with_rows(mut self, rows: Vec<Vec<u64>>, spine: i64) -> Self {
        self.rows = rows;
        self.spine = spine;
        self
    }

    pub fn with_columns(mut self, columns: Vec<u64>) -> Self {
        self.columns = columns;
        self
    }

    pub fn with_cycle(mut self, cycle: i64) -> Self {
        self.cycle = cycle;
        self
    }
}

impl Drop for Op {
    fn drop(&mut self) {
        if self.branches.is_empty() {
            return;
        }
        let mut stack = std::mem::take(&mut self.branches);
        while let Some(mut region) = stack.pop() {
            for mut op in region.plan.drain(..) {
                stack.append(&mut op.branches);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Layout {
    pub version: u32,
    pub inputs: Vec<Slot>,
    pub output: Slot,
    pub buffers: Vec<Buffer>,
    pub plan: Vec<Op>,
    pub holes: Vec<HoleSpec>,
    pub hash: String,
    pub nat_output_support: Option<u64>,
}

impl Layout {
    pub fn to_json(&self) -> Result<String, RumError> {
        serde_json::to_string(self)
            .map_err(|e| RumError::lir_violation(crate::diag::diag_msg!("layout json: {e}")))
    }

    pub fn seal(mut self) -> Result<Self, RumError> {
        #[cfg(not(kani))]
        {
            self.hash = layout_hash(&self)?;
        }
        #[cfg(kani)]
        {
            self.hash = String::new();
        }
        Ok(self)
    }
}

#[cfg(not(kani))]
fn check(ok: bool, msg: impl Into<String>) -> Result<(), RumError> {
    if ok {
        Ok(())
    } else {
        Err(RumError::lir_violation(msg.into()))
    }
}

#[cfg(kani)]
fn check(ok: bool, msg: &'static str) -> Result<(), RumError> {
    if ok {
        Ok(())
    } else {
        Err(RumError::lir_violation(msg))
    }
}

fn is_ascii_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

fn verify_spec(spec: &str, args: &[&[i64]], result: &[i64]) -> Result<(), RumError> {
    let Some((lhs, rhs)) = spec.split_once("->") else {
        return Err(RumError::lir_violation("einsum arity"));
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    check(
        terms.len() == args.len() && (args.len() == 1 || args.len() == 2),
        "einsum arity",
    )?;
    let mut dims: SmallMap<char, i64> = SmallMap::new();
    let mut counts: SmallMap<char, usize> = SmallMap::new();
    for (term, axes) in terms.iter().zip(args.iter()) {
        let Some(rest) = term.strip_prefix("...") else {
            return Err(RumError::lir_violation("einsum axes"));
        };
        check(rest.len() == axes.len(), "einsum axes")?;
        for (label, &length) in rest.chars().zip(axes.iter()) {
            check(is_ascii_letter(label), "einsum contracted dimensions")?;
            let existing = *dims.entry(label).or_insert(length);
            check(existing == length, "einsum contracted dimensions")?;
            *counts.entry(label).or_insert(0) += 1;
        }
    }
    let Some(rhs_rest) = rhs.strip_prefix("...") else {
        return Err(RumError::lir_violation("einsum output"));
    };
    let mut out_shape = Vec::with_capacity(rhs_rest.len());
    for c in rhs_rest.chars() {
        let Some(&d) = dims.get(&c) else {
            return Err(RumError::lir_violation("einsum output"));
        };
        out_shape.push(d);
        *counts.entry(c).or_insert(0) += 1;
    }
    check(out_shape == result, "einsum result shape")?;
    check(counts.values().all(|&n| n == 2), "unpaired tensor wires")?;
    Ok(())
}

fn calls_hole(region: &Region) -> bool {
    let mut stack = vec![region];
    while let Some(r) = stack.pop() {
        for op in &r.plan {
            if op.tag == "Hole" {
                return true;
            }
            for b in &op.branches {
                stack.push(b);
            }
        }
    }
    false
}

fn any_typed(plan: &[Op]) -> bool {
    plan.iter()
        .any(|op| op.ty.is_some() || !op.branches.is_empty())
}

pub fn verify_lir(layout: &Layout) -> Result<(), RumError> {
    verify_lir_inner(layout, true)
}

pub fn verify_lir_unsealed(layout: &Layout) -> Result<(), RumError> {
    verify_lir_inner(layout, false)
}

fn verify_lir_inner(layout: &Layout, check_hash: bool) -> Result<(), RumError> {
    check(layout.version == RUM_IR_VERSION, "unknown layout")?;
    let mut declared: SmallSet<&str> = SmallSet::new();
    for h in &layout.holes {
        check(
            is_identifier(&h.name) && declared.insert(h.name.as_str()),
            "invalid or duplicate hole signature",
        )?;
        let _ = h.in_type.shape()?;
        let _ = h.out_type.shape()?;
    }
    for s in layout.inputs.iter().chain(std::iter::once(&layout.output)) {
        check(s.shape == s.ty.shape()?, "incorrect signature")?;
    }
    check(
        matches!(layout.output.ty, Type::Bool | Type::Vec(_) | Type::Nat),
        "expected fully applied output",
    )?;
    check(
        layout
            .plan
            .last()
            .map(|op| op.tag == "Output")
            .unwrap_or(false),
        "missing Output",
    )?;

    let mut data: SmallMap<&str, &Buffer> = SmallMap::new();
    for b in &layout.buffers {
        check(
            data.insert(b.name.as_str(), b).is_none(),
            "duplicate buffer name",
        )?;
        check(is_identifier(&b.name), "bad buffer metadata")?;
        let total = checked_prod_u64(&b.shape)?;
        let mut seen = SmallSet::new();
        for &(idx, val) in &b.entries {
            check(
                idx < total && val == 1 && seen.insert(idx),
                "bad sparse entries",
            )?;
        }
    }

    let mut used_buffers: SmallSet<&str> = SmallSet::new();
    let typed = any_typed(&layout.plan);
    type ScopeTask<'a> = (&'a [Op], &'a [Slot], i64, Slot, bool);
    let mut pending: Vec<ScopeTask<'_>> = vec![(
        &layout.plan,
        &layout.inputs,
        (layout.plan.len() as i64) - 1,
        layout.output.clone(),
        false,
    )];

    while let Some((plan, params, result, expected, local)) = pending.pop() {
        let mut uses: SmallMap<i64, usize> = SmallMap::new();
        let mut slots: Vec<i64> = Vec::new();
        check(
            result >= 0 && result == (plan.len() as i64) - 1,
            "invalid result reference",
        )?;

        for (i, op) in plan.iter().enumerate() {
            let ii = i as i64;
            for &j in &op.args {
                check(
                    j >= 0 && j < ii,
                    crate::diag::diag_msg!("bad reference %{i}"),
                )?;
                *uses.entry(j).or_insert(0) += 1;
            }
            let refs: Vec<&Op> = op.args.iter().map(|&j| &plan[j as usize]).collect();
            let args: Vec<&[i64]> = refs.iter().map(|r| r.shape.as_slice()).collect();

            check(
                (matches!(op.tag.as_str(), "Input" | "Param" | "Hole") || op.slot == -1)
                    && (op.tag == "Basis" || op.index == -1)
                    && (op.tag == "ContractStatic" || op.columns.is_empty())
                    && (matches!(op.tag.as_str(), "ContractCaptured" | "ContractFactors")
                        || (op.rows.is_empty() && op.spine == 0))
                    && (matches!(op.tag.as_str(), "ConstTensor" | "Unfold") || op.buf.is_empty())
                    && (op.tag == "Unfold" || op.cycle == -1)
                    && (op.tag == "Einsum" || op.spec.is_empty())
                    && (matches!(op.tag.as_str(), "IfRegion" | "Unfold" | "LambdaRegion")
                        || op.branches.is_empty()),
                crate::diag::diag_msg!("unexpected op metadata %{i}"),
            )?;

            if op.ty.as_ref() == Some(&Type::Nat) {
                check(op.shape == [-1], crate::diag::diag_msg!("bad shape %{i}"))?;
            } else {
                let _ = checked_prod_u64(&op.shape).map_err(|_| {
                    RumError::lir_violation(crate::diag::diag_msg!("bad shape %{i}"))
                })?;
            }

            match op.tag.as_str() {
                "Input" | "Param" => {
                    check(
                        op.tag == if local { "Param" } else { "Input" },
                        "implicit module input or invalid parameter scope",
                    )?;
                    check(
                        args.is_empty()
                            && op.slot >= 0
                            && (op.slot as usize) < params.len()
                            && op.shape == params[op.slot as usize].shape
                            && (!typed || op.ty.as_ref() == Some(&params[op.slot as usize].ty)),
                        crate::diag::diag_msg!("bad slot %{i}"),
                    )?;
                    slots.push(op.slot);
                }
                "Hole" => {
                    check(
                        op.slot >= 0 && (op.slot as usize) < layout.holes.len(),
                        crate::diag::diag_msg!("bad hole index %{i}"),
                    )?;
                    let spec = &layout.holes[op.slot as usize];
                    check(
                        refs.len() == 1
                            && refs[0].ty.as_ref() == Some(&spec.in_type)
                            && refs[0].shape == spec.in_type.shape()?
                            && op.ty.as_ref() == Some(&spec.out_type)
                            && op.shape == spec.out_type.shape()?,
                        crate::diag::diag_msg!("bad hole signature for {} at %{i}", spec.name),
                    )?;
                }
                "Basis" if op.ty.as_ref() == Some(&Type::Nat) => {
                    check(args.is_empty() && op.index >= 0, "bad Nat basis")?;
                }
                "Basis" => {
                    check(
                        args.is_empty()
                            && op.shape == [2]
                            && (op.index == 0 || op.index == 1)
                            && (!typed || op.ty.as_ref() == Some(&Type::Bool)),
                        "bad Bool basis",
                    )?;
                }
                "Shift" => {
                    check(
                        refs.len() == 1
                            && refs[0].ty.as_ref() == Some(&Type::Nat)
                            && op.ty.as_ref() == Some(&Type::Nat),
                        "bad Nat shift",
                    )?;
                }
                "Add" => {
                    check(
                        refs.len() == 2
                            && refs[0].ty.as_ref() == Some(&Type::Nat)
                            && refs[1].ty.as_ref() == Some(&Type::Nat)
                            && op.ty.as_ref() == Some(&Type::Nat)
                            && op.args[0] != op.args[1],
                        "bad Nat add",
                    )?;
                }
                "LambdaRegion" => {
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("invalid function region"));
                    };
                    let Some((dom, cod)) = op_ty.as_fun() else {
                        return Err(RumError::lir_violation("invalid function region"));
                    };
                    let distinct: SmallSet<i64> = op.args.iter().copied().collect();
                    check(
                        op.shape == op_ty.shape()?
                            && op.branches.len() == 1
                            && distinct.len() == op.args.len()
                            && (refs.iter().any(|r| r.ty.as_ref() == Some(&Type::Nat))
                                || calls_hole(&op.branches[0])),
                        "invalid function region",
                    )?;
                    let fn_body = &op.branches[0];
                    check(
                        fn_body.params.len() == refs.len() + 1,
                        "function region signature mismatch",
                    )?;
                    for (s, r) in fn_body.params[..refs.len()].iter().zip(refs.iter()) {
                        check(
                            r.ty.as_ref() == Some(&s.ty)
                                && s.shape == r.shape
                                && s.shape == s.ty.shape()?,
                            "function region signature mismatch",
                        )?;
                    }
                    let last_p = &fn_body.params[refs.len()];
                    check(
                        &last_p.ty == dom && last_p.shape == dom.shape()?,
                        "function region signature mismatch",
                    )?;
                    let result_slot = Slot {
                        name: "result".to_string(),
                        ty: cod.clone(),
                        shape: cod.shape()?,
                    };
                    pending.push((
                        &fn_body.plan,
                        &fn_body.params,
                        fn_body.result,
                        result_slot,
                        true,
                    ));
                }
                "Unfold" => {
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("invalid iteration"));
                    };
                    check(
                        refs.len() == 2
                            && op.args[0] != op.args[1]
                            && refs[0].ty.as_ref() == Some(&Type::Nat)
                            && refs[1].ty.as_ref() == Some(op_ty)
                            && refs[1].shape == op.shape
                            && op.shape == op_ty.shape()?
                            && op.branches.len() == 1,
                        "invalid iteration",
                    )?;
                    let body = &op.branches[0];
                    check(
                        body.params.len() == 1
                            && &body.params[0].ty == op_ty
                            && body.params[0].shape == op.shape,
                        "invalid iteration parameter",
                    )?;
                    pending.push((
                        &body.plan,
                        &body.params,
                        body.result,
                        body.params[0].clone(),
                        true,
                    ));
                    if !op.buf.is_empty() {
                        check(
                            *op_ty != Type::Nat
                                && data.contains_key(op.buf.as_str())
                                && !calls_hole(body),
                            "invalid iteration powers",
                        )?;
                        let dims = &data[&op.buf.as_str()].shape;
                        let sz = checked_prod_u64(&op.shape)? as i64;
                        check(
                            dims.len() == 3
                                && dims[0] >= 1
                                && dims[1] == sz
                                && dims[2] == sz
                                && op.cycle >= 0
                                && op.cycle < dims[0],
                            "invalid power shapes",
                        )?;
                        used_buffers.insert(op.buf.as_str());
                    } else {
                        check(op.cycle == -1, "cycle without powers")?;
                    }
                }
                "ConstTensor" => {
                    let Some(b) = data.get(op.buf.as_str()) else {
                        return Err(RumError::lir_violation("unknown constant"));
                    };
                    check(args.is_empty() && b.shape == op.shape, "unknown constant")?;
                    used_buffers.insert(op.buf.as_str());
                }
                "Reshape" => {
                    check(args.len() == 1, "bad reshape")?;
                    check(
                        checked_prod_u64(args[0])? == checked_prod_u64(&op.shape)?,
                        "bad reshape",
                    )?;
                    check(!typed || op.ty == refs[0].ty, "reshape changes type")?;
                }
                "ContractFactors" => {
                    let distinct: SmallSet<i64> = op.args.iter().copied().collect();
                    let Some(fn_ty) = refs.first().and_then(|r| r.ty.as_ref()) else {
                        return Err(RumError::lir_violation("invalid factored contraction"));
                    };
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("invalid factored contraction"));
                    };
                    check(
                        typed
                            && fn_ty.is_fun()
                            && op.spine >= 1
                            && refs[0].shape == fn_ty.shape()?
                            && op.shape == op_ty.shape()?
                            && distinct.len() == op.args.len(),
                        "invalid factored contraction",
                    )?;
                    for r in &refs[1..] {
                        let Some(ref rty) = r.ty else {
                            return Err(RumError::lir_violation("invalid factored contraction"));
                        };
                        check(r.shape == rty.shape()?, "invalid factored contraction")?;
                    }
                    let mut dimensions: Vec<u64> = Vec::with_capacity(op.spine as usize);
                    let mut cur = fn_ty;
                    for _ in 0..op.spine {
                        let Some((dom, cod)) = cur.as_fun() else {
                            return Err(RumError::lir_violation("invalid factored spine"));
                        };
                        dimensions.push(dom.dim()?);
                        cur = cod;
                    }
                    check(cur == op_ty, "invalid factored contraction result")?;
                    let mut tail_prod: u64 = 1;
                    for &d in &dimensions[1..] {
                        tail_prod = tail_prod.checked_mul(d).ok_or_else(|| {
                            RumError::lir_violation("invalid factored contraction axes")
                        })?;
                    }
                    let mut widths = vec![dimensions[0], tail_prod];
                    for r in &refs[1..] {
                        widths.push(checked_prod_u64(&r.shape)?);
                    }
                    let mut sorted_rows = op.rows.clone();
                    sorted_rows.sort();
                    check(sorted_rows == op.rows, "invalid factored contraction axes")?;
                    for row in &op.rows {
                        check(
                            row.len() == widths.len(),
                            "invalid factored contraction axes",
                        )?;
                        for (&j, &d) in row.iter().zip(widths.iter()) {
                            check(j < d, "invalid factored contraction axes")?;
                        }
                    }
                }
                "ContractCaptured" => {
                    let Some(fn_ty) = refs.first().and_then(|r| r.ty.as_ref()) else {
                        return Err(RumError::lir_violation("invalid captured contraction"));
                    };
                    let Some((fn_arg, fn_res)) = fn_ty.as_fun() else {
                        return Err(RumError::lir_violation("invalid captured contraction"));
                    };
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("invalid captured contraction"));
                    };
                    check(
                        typed
                            && fn_arg.is_fun()
                            && op.spine >= 0
                            && (op.spine as usize) < refs.len()
                            && refs[0].shape == fn_ty.shape()?
                            && op.shape == op_ty.shape()?,
                        "invalid captured contraction",
                    )?;
                    for r in &refs[1..] {
                        let Some(ref rty) = r.ty else {
                            return Err(RumError::lir_violation("invalid captured contraction"));
                        };
                        check(r.shape == rty.shape()?, "invalid captured contraction")?;
                    }
                    let mut cur = fn_res;
                    let start_idx = refs.len() - (op.spine as usize);
                    for operand in &refs[start_idx..] {
                        let Some((dom, cod)) = cur.as_fun() else {
                            return Err(RumError::lir_violation(
                                "invalid curried contraction operand",
                            ));
                        };
                        check(
                            operand.ty.as_ref() == Some(dom),
                            "invalid curried contraction operand",
                        )?;
                        cur = cod;
                    }
                    check(cur == op_ty, "invalid curried contraction result")?;
                    let mut widths = vec![fn_arg.dim()?];
                    for r in &refs[1..] {
                        widths.push(checked_prod_u64(&r.shape)?);
                    }
                    let mut sorted_rows = op.rows.clone();
                    sorted_rows.sort();
                    check(sorted_rows == op.rows, "invalid captured contraction axes")?;
                    for row in &op.rows {
                        check(
                            row.len() == widths.len(),
                            "invalid captured contraction axes",
                        )?;
                        for (&v, &d) in row.iter().zip(widths.iter()) {
                            check(v < d, "invalid captured contraction axes")?;
                        }
                    }
                }
                "ContractStatic" => {
                    check(refs.len() == 1, "invalid static contraction")?;
                    let Some(fn_ty) = refs[0].ty.as_ref() else {
                        return Err(RumError::lir_violation("invalid static contraction"));
                    };
                    let Some((fn_arg, fn_res)) = fn_ty.as_fun() else {
                        return Err(RumError::lir_violation("invalid static contraction"));
                    };
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("invalid static contraction"));
                    };
                    let mut sorted_cols = op.columns.clone();
                    sorted_cols.sort();
                    let arg_dim = fn_arg.dim()?;
                    check(
                        typed
                            && fn_arg.is_fun()
                            && fn_res == op_ty
                            && refs[0].shape == fn_ty.shape()?
                            && op.shape == op_ty.shape()?
                            && sorted_cols == op.columns
                            && op.columns.iter().all(|&j| j < arg_dim),
                        "invalid static contraction",
                    )?;
                }
                "Einsum" => {
                    verify_spec(&op.spec, &args, &op.shape)?;
                    if typed {
                        let ok = refs.len() == 2
                            && refs[0]
                                .ty
                                .as_ref()
                                .and_then(|t| t.as_fun())
                                .map(|(dom, cod)| {
                                    refs[1].ty.as_ref() == Some(dom) && op.ty.as_ref() == Some(cod)
                                })
                                .unwrap_or(false);
                        check(ok, "ill-typed contraction")?;
                        check(op.spec == "...ij,...j->...i", "invalid application")?;
                    }
                }
                "IfRegion" => {
                    check(
                        !refs.is_empty()
                            && refs[0].ty.as_ref() == Some(&Type::Bool)
                            && args[0] == [2],
                        "invalid If selector",
                    )?;
                    let distinct: SmallSet<i64> = op.args.iter().copied().collect();
                    check(distinct.len() == op.args.len(), "duplicate region operand")?;
                    let Some(ref op_ty) = op.ty else {
                        return Err(RumError::lir_violation("missing branch or output type"));
                    };
                    check(op.branches.len() == 2, "missing branch or output type")?;
                    check(op.shape == op_ty.shape()?, "invalid region result shape")?;
                    for branch in &op.branches {
                        check(
                            branch.params.len() == refs.len() - 1,
                            "branch signature mismatch",
                        )?;
                        for (p, r) in branch.params.iter().zip(refs[1..].iter()) {
                            check(
                                r.ty.as_ref() == Some(&p.ty)
                                    && p.shape == r.shape
                                    && p.shape == p.ty.shape()?,
                                "branch signature mismatch",
                            )?;
                        }
                        pending.push((
                            &branch.plan,
                            &branch.params,
                            branch.result,
                            Slot {
                                name: "result".to_string(),
                                ty: op_ty.clone(),
                                shape: op.shape.clone(),
                            },
                            true,
                        ));
                    }
                }
                "Output" => {
                    check(
                        !local
                            && ii == result
                            && args.len() == 1
                            && args[0] == expected.shape.as_slice()
                            && op.shape == expected.shape
                            && (!typed || refs[0].ty.as_ref() == Some(&expected.ty)),
                        "bad output",
                    )?;
                }
                _ => {
                    return Err(RumError::lir_violation(crate::diag::diag_msg!(
                        "unknown op %{i}"
                    )))
                }
            }

            if typed {
                let Some(ref op_ty) = op.ty else {
                    return Err(RumError::lir_violation("invalid typed shape"));
                };
                if *op_ty != Type::Nat {
                    check(
                        checked_prod_u64(&op.shape)? == op_ty.dim()?,
                        "invalid typed shape",
                    )?;
                }
            }
        }

        slots.sort_unstable();
        let expected_slots: Vec<i64> = (0..params.len() as i64).collect();
        check(slots == expected_slots, "input coverage")?;
        for i in 0..result {
            check(uses.get(&i).copied().unwrap_or(0) == 1, "single use")?;
        }
        let r_op = &plan[result as usize];
        check(
            r_op.shape == expected.shape && (!typed || r_op.ty.as_ref() == Some(&expected.ty)),
            "incompatible branch result",
        )?;
    }

    let all_bufs: SmallSet<&str> = data.keys().copied().collect();
    check(used_buffers == all_bufs, "unused buffer")?;
    #[cfg(not(kani))]
    if check_hash {
        check(layout_hash(layout)? == layout.hash, "content hash mismatch")?;
    }
    #[cfg(kani)]
    let _ = check_hash;
    Ok(())
}

pub fn show(layout: &Layout) -> String {
    let mut lines = vec![format!("rumc ir {} {}", layout.version, layout.hash)];
    for h in &layout.holes {
        let ty = Type::fun(h.in_type.clone(), h.out_type.clone());
        lines.push(format!("extern {} : {}", h.name, ty));
    }

    enum Task<'a> {
        Op(String, usize, &'a Op),
        Text(String),
    }

    let mut tasks: Vec<Task<'_>> = layout
        .plan
        .iter()
        .enumerate()
        .rev()
        .map(|(i, op)| Task::Op(String::new(), i, op))
        .collect();

    while let Some(task) = tasks.pop() {
        match task {
            Task::Text(s) => lines.push(s),
            Task::Op(indent, i, op) => {
                let detail = match op.tag.as_str() {
                    "Input" | "Param" => op.slot.to_string(),
                    "Basis" => op.index.to_string(),
                    "ConstTensor" => op.buf.clone(),
                    "Einsum" => op.spec.clone(),
                    "Unfold" => {
                        if !op.buf.is_empty() {
                            format!("powers={} cycle={}", op.buf, op.cycle)
                        } else {
                            String::new()
                        }
                    }
                    "Hole" => layout
                        .holes
                        .get(op.slot as usize)
                        .map(|h| h.name.clone())
                        .unwrap_or_default(),
                    _ => String::new(),
                };
                let refs = op
                    .args
                    .iter()
                    .map(|j| format!("%{j}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let shape_str = format_py_tuple(&op.shape);
                let mut line = String::new();
                let _ = write!(
                    line,
                    "{indent}%{i} = {}({refs}) {detail} : {shape_str}",
                    op.tag
                );
                lines.push(line);

                let labels: &[&str] = match op.tag.as_str() {
                    "Unfold" => &["step"],
                    "LambdaRegion" => &["column"],
                    _ => &["then", "else"],
                };
                for (label, graph) in labels.iter().zip(op.branches.iter()).rev() {
                    tasks.push(Task::Text(format!("{indent}    yield %{}", graph.result)));
                    for (j, q) in graph.plan.iter().enumerate().rev() {
                        tasks.push(Task::Op(format!("{indent}    "), j, q));
                    }
                    tasks.push(Task::Text(format!("{indent}  {label}:")));
                }
            }
        }
    }

    lines.join("\n")
}

fn format_py_tuple(shape: &[i64]) -> String {
    match shape {
        [] => "()".to_string(),
        [x] => format!("({x},)"),
        _ => {
            let inner = shape
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({inner})")
        }
    }
}
