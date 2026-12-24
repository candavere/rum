use crate::diag::RumError;
#[cfg(not(kani))]
use crate::lir::{verify_lir, verify_lir_unsealed, Buffer, Layout, Op};
#[cfg(kani)]
use crate::lir::{verify_lir_unsealed, Buffer, Layout, Op};
use crate::lower::{coordinates, Budget, CaptureKey};
use crate::smallmap::{SmallMap, SmallSet};
use crate::tir::{NodeId, TirKind, TypedProgram};
use crate::types::{checked_prod_u64, Type};

pub fn with_powers(
    op: Op,
    program: &TypedProgram,
    node_id: NodeId,
    budget: &mut Budget,
) -> Result<Op, RumError> {
    if budget.power_ops >= budget.ops {
        return Ok(op);
    }
    let mandatory = budget.basis_ops;
    budget.basis_ops = budget.power_ops;
    let res = try_powers(&op, program, node_id, budget);
    budget.power_ops = budget.basis_ops;
    budget.basis_ops = mandatory;
    match res {
        Ok(out) => Ok(out),
        Err(err) if err.code() == "R0405" => Ok(op),
        Err(err) => Err(err),
    }
}

fn try_powers(
    op: &Op,
    program: &TypedProgram,
    node_id: NodeId,
    budget: &mut Budget,
) -> Result<Op, RumError> {
    let size = checked_prod_u64(&op.shape)?;
    let node = &program.nodes[node_id.0 as usize];
    if node.children.len() != 3 {
        return Ok(op.clone());
    }
    let body = node.children[2];
    let Some(sq) = size.checked_mul(size) else {
        return Ok(op.clone());
    };
    let avail = budget
        .dense
        .saturating_sub(budget.dense_buffers)
        .saturating_sub(budget.power_elems);
    if size == 0 || sq > avail {
        return Ok(op.clone());
    }
    let Some(binder) = node.binder else {
        return Ok(op.clone());
    };
    let body_ctx = program
        .ctx_of(program.nodes[body.0 as usize].ctx)
        .unwrap_or(&[]);
    if body_ctx != [binder] {
        return Ok(op.clone());
    }

    let mut todo = vec![body];
    let mut seen = SmallSet::new();
    while let Some(nid) = todo.pop() {
        if !seen.insert(nid.0) {
            continue;
        }
        let n = &program.nodes[nid.0 as usize];
        if !matches!(
            n.kind,
            TirKind::Var
                | TirKind::App
                | TirKind::True
                | TirKind::False
                | TirKind::Fun
                | TirKind::If
                | TirKind::Zero
                | TirKind::Numeral
                | TirKind::Succ
                | TirKind::Iter
        ) {
            return Ok(op.clone());
        }
        todo.extend(n.children.iter().copied());
    }

    let mut step: Vec<Vec<u64>> = Vec::with_capacity(size as usize);
    for i in 0..size {
        let mut env = SmallMap::new();
        env.insert(CaptureKey::Binder(binder), vec![i]);
        let mut cols = coordinates(program, body, &env, budget)?;
        cols.sort_unstable();
        step.push(cols);
    }

    let mut current: Vec<Vec<u64>> = (0..size).map(|i| vec![i]).collect();
    let mut powers: SmallMap<Vec<Vec<u64>>, usize> = SmallMap::new();
    let mut entries: Vec<(u64, u64)> = Vec::new();
    while !powers.contains_key(&current) {
        let count = (powers.len() + 1) as u64;
        let needed = count.saturating_mul(sq);
        if needed > avail || count > budget.max_nat_support {
            return Ok(op.clone());
        }
        budget.basis_step(size)?;
        let p_idx = (count - 1) as usize;
        powers.insert(current.clone(), p_idx);
        let mut following: Vec<Vec<u64>> = Vec::with_capacity(size as usize);
        for (j, rows) in current.iter().enumerate() {
            let uniq: SmallSet<u64> = rows.iter().copied().collect();
            if uniq.len() != rows.len() {
                return Ok(op.clone());
            }
            for &i in rows {
                let idx = ((p_idx as u64) * size + i) * size + (j as u64);
                entries.push((idx, 1));
            }
            let sum_len: u64 = rows.iter().map(|&i| step[i as usize].len() as u64).sum();
            budget.basis_step(sum_len)?;
            let mut next_rows: Vec<u64> = Vec::new();
            for &i in rows {
                next_rows.extend_from_slice(&step[i as usize]);
            }
            next_rows.sort_unstable();
            following.push(next_rows);
        }
        current = following;
    }

    let cycle = powers[&current] as i64;
    let name = format!("powers_{}", budget.buffers.len());
    let num_powers = powers.len() as u64;
    budget.power_elems = budget.power_elems.saturating_add(num_powers * sq);
    entries.sort_unstable();
    budget.buffers.push(Buffer {
        name: name.clone(),
        shape: vec![num_powers as i64, size as i64, size as i64],
        entries,
    });
    let mut out = op.clone();
    out.buf = name;
    out.cycle = cycle;
    Ok(out)
}

#[derive(Debug, Clone, Default)]
struct Fact {
    length: Option<u64>,
    coords: Option<Vec<u64>>,
}

fn fit_powers(raw: Layout, dense: u64, seal: bool) -> Result<Layout, RumError> {
    let mut used: u64 = 0;
    for b in &raw.buffers {
        if !b.name.starts_with("powers_") {
            used = used.saturating_add(checked_prod_u64(&b.shape)?);
        }
    }
    let mut spare = dense.saturating_sub(used);
    let mut omit: SmallSet<String> = SmallSet::new();
    for b in &raw.buffers {
        if b.name.starts_with("powers_") {
            let sz = checked_prod_u64(&b.shape)?;
            if sz > spare {
                omit.insert(b.name.clone());
            } else {
                spare -= sz;
            }
        }
    }
    if omit.is_empty() {
        return Ok(raw);
    }
    fn strip_powers(plan: &mut [Op], omit: &SmallSet<String>) {
        for op in plan.iter_mut() {
            if op.tag == "Unfold" && omit.contains(&op.buf) {
                op.buf.clear();
                op.cycle = -1;
            }
            for b in &mut op.branches {
                strip_powers(&mut b.plan, omit);
            }
        }
    }
    let mut plan = raw.plan;
    strip_powers(&mut plan, &omit);
    let buffers = raw
        .buffers
        .into_iter()
        .filter(|b| !omit.contains(&b.name))
        .collect();
    let res = Layout {
        plan,
        buffers,
        ..raw
    };
    if seal {
        seal_and_verify(res)
    } else {
        verify_lir_unsealed(&res)?;
        Ok(res)
    }
}

#[cfg(not(kani))]
fn seal_and_verify(res: Layout) -> Result<Layout, RumError> {
    let res = res.seal()?;
    verify_lir(&res)?;
    Ok(res)
}

#[cfg(kani)]
fn seal_and_verify(res: Layout) -> Result<Layout, RumError> {
    verify_lir_unsealed(&res)?;
    Ok(res)
}

fn plan_has_nat(plan: &[Op]) -> bool {
    let mut stack: Vec<&[Op]> = vec![plan];
    while let Some(p) = stack.pop() {
        for op in p {
            if op.ty.as_ref() == Some(&Type::Nat) {
                return true;
            }
            for b in &op.branches {
                stack.push(&b.plan);
            }
        }
    }
    false
}

fn plan_has_hole(plan: &[Op]) -> bool {
    plan.iter()
        .any(|op| op.tag == "Hole" || op.branches.iter().any(|b| plan_has_hole(&b.plan)))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct OpPath(Vec<usize>);

pub fn finish(raw: Layout, limit: u64, dense: u64, max_ops: u64) -> Result<Layout, RumError> {
    finish_inner(raw, limit, dense, max_ops, true)
}

pub fn finish_inner(
    mut raw: Layout,
    limit: u64,
    dense: u64,
    max_ops: u64,
    seal: bool,
) -> Result<Layout, RumError> {
    if !raw.plan.iter().any(|op| {
        op.ty.as_ref() == Some(&Type::Nat) || op.tag == "Unfold" || !op.branches.is_empty()
    }) {
        return Ok(raw);
    }
    if !plan_has_nat(&raw.plan) {
        return Ok(raw);
    }
    raw = fit_powers(raw, dense, seal)?;
    let any_hole = plan_has_hole(&raw.plan);
    let can_fold = raw.holes.is_empty() || any_hole;
    let stored: SmallMap<String, Buffer> = raw
        .buffers
        .iter()
        .cloned()
        .map(|b| (b.name.clone(), b))
        .collect();

    let mut folds: SmallMap<OpPath, Vec<u64>> = SmallMap::new();
    let mut work: u64 = 0;
    let mut attempts: u64 = 0;
    let work_limit = max_ops.saturating_mul(4);

    #[allow(clippy::too_many_arguments)]
    fn inspect(
        plan: &[Op],
        params: &[Fact],
        path: &mut Vec<usize>,
        optional: bool,
        can_fold: bool,
        limit: u64,
        max_ops: u64,
        work_limit: u64,
        stored: &SmallMap<String, Buffer>,
        folds: &mut SmallMap<OpPath, Vec<u64>>,
        work: &mut u64,
        attempts: &mut u64,
    ) -> Result<Fact, RumError> {
        let mut facts: Vec<Fact> = Vec::with_capacity(plan.len());
        let mut closed: Vec<bool> = Vec::with_capacity(plan.len());

        for (idx, op) in plan.iter().enumerate() {
            if optional {
                *attempts = attempts.saturating_add(1);
                if *attempts > max_ops {
                    return Ok(Fact::default());
                }
            } else {
                *work = work.saturating_add(1);
            }
            if *work > work_limit {
                return Err(RumError::layout(
                    "R0405",
                    crate::diag::diag_msg!("iteration analysis exceeded {work_limit} operations"),
                    "Reduce nested counts or raise max_plan_ops.",
                ));
            }
            let args_closed = op.args.iter().all(|&j| closed[j as usize]);
            let branch_opaque = op.branches.iter().any(|b| plan_has_hole(&b.plan));
            let is_closed = !matches!(op.tag.as_str(), "Input" | "Param" | "Hole")
                && args_closed
                && !branch_opaque;
            closed.push(is_closed);

            let mut f = Fact::default();
            match op.tag.as_str() {
                "Param" => {
                    f = params[op.slot as usize].clone();
                }
                "Basis" => {
                    f = Fact {
                        length: if op.ty.as_ref() == Some(&Type::Nat) {
                            Some((op.index as u64).saturating_add(1))
                        } else {
                            None
                        },
                        coords: Some(vec![op.index as u64]),
                    };
                }
                "ConstTensor" => {
                    if let Some(buf) = stored.get(&op.buf) {
                        f = Fact {
                            length: None,
                            coords: Some(buf.entries.iter().map(|&(i, _)| i).collect()),
                        };
                    }
                }
                "Shift" => {
                    let x = &facts[op.args[0] as usize];
                    f = Fact {
                        length: x.length.map(|l| l.saturating_add(1)),
                        coords: x
                            .coords
                            .as_ref()
                            .map(|cs| cs.iter().map(|&i| i + 1).collect()),
                    };
                }
                "Add" => {
                    let x = &facts[op.args[0] as usize];
                    let y = &facts[op.args[1] as usize];
                    f = Fact {
                        length: match (x.length, y.length) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        },
                        coords: None,
                    };
                }
                "Reshape" | "Output" => {
                    f = facts[op.args[0] as usize].clone();
                }
                "Einsum" => {
                    let matrix = &facts[op.args[0] as usize];
                    let vector = &facts[op.args[1] as usize];
                    if let (Some(mc), Some(vc)) = (&matrix.coords, &vector.coords) {
                        let width = checked_prod_u64(&plan[op.args[1] as usize].shape)?;
                        if width > 0 {
                            let cols: SmallSet<u64> = vc.iter().copied().collect();
                            let out: Vec<u64> = mc
                                .iter()
                                .copied()
                                .filter(|&i| cols.contains(&(i % width)))
                                .map(|i| i / width)
                                .collect();
                            f = Fact {
                                length: None,
                                coords: Some(out),
                            };
                        }
                    }
                }
                "IfRegion" => {
                    let sub_params: Vec<Fact> = op.args[1..]
                        .iter()
                        .map(|&j| facts[j as usize].clone())
                        .collect();
                    path.push(idx);
                    path.push(0);
                    let yes = inspect(
                        &op.branches[0].plan,
                        &sub_params,
                        path,
                        optional,
                        can_fold,
                        limit,
                        max_ops,
                        work_limit,
                        stored,
                        folds,
                        work,
                        attempts,
                    )?;
                    path.pop();
                    path.push(1);
                    let no = inspect(
                        &op.branches[1].plan,
                        &sub_params,
                        path,
                        optional,
                        can_fold,
                        limit,
                        max_ops,
                        work_limit,
                        stored,
                        folds,
                        work,
                        attempts,
                    )?;
                    path.pop();
                    path.pop();
                    let selected = facts[op.args[0] as usize].coords.as_deref();
                    f = Fact {
                        length: match (yes.length, no.length) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        },
                        coords: if selected == Some(&[0]) {
                            yes.coords
                        } else if selected == Some(&[1]) {
                            no.coords
                        } else {
                            None
                        },
                    };
                }
                "LambdaRegion" => {
                    let mut sub_params: Vec<Fact> =
                        op.args.iter().map(|&j| facts[j as usize].clone()).collect();
                    sub_params.push(Fact::default());
                    path.push(idx);
                    path.push(0);
                    let _ = inspect(
                        &op.branches[0].plan,
                        &sub_params,
                        path,
                        optional,
                        can_fold,
                        limit,
                        max_ops,
                        work_limit,
                        stored,
                        folds,
                        work,
                        attempts,
                    )?;
                    path.pop();
                    path.pop();
                }
                "Unfold" => {
                    let count = &facts[op.args[0] as usize];
                    let initial = &facts[op.args[1] as usize];
                    let body = &op.branches[0];
                    path.push(idx);
                    path.push(0);
                    if op.ty.as_ref() == Some(&Type::Nat) {
                        if count.length.is_none() || count.length == Some(1) {
                            let _ = inspect(
                                &body.plan,
                                &[Fact::default()],
                                path,
                                optional,
                                can_fold,
                                limit,
                                max_ops,
                                work_limit,
                                stored,
                                folds,
                                work,
                                attempts,
                            )?;
                        }
                        if let Some(clen) = count.length {
                            let mut state = initial.clone();
                            let mut longest = state.length;
                            let mut chosen = if count.coords.as_deref() == Some(&[0]) {
                                state.coords.clone()
                            } else {
                                None
                            };
                            for k in 1..clen {
                                state = inspect(
                                    &body.plan,
                                    &[state],
                                    path,
                                    optional,
                                    can_fold,
                                    limit,
                                    max_ops,
                                    work_limit,
                                    stored,
                                    folds,
                                    work,
                                    attempts,
                                )?;
                                longest = match (longest, state.length) {
                                    (Some(a), Some(b)) => Some(a.max(b)),
                                    _ => None,
                                };
                                if count.coords.as_deref() == Some(&[k]) {
                                    chosen = state.coords.clone();
                                }
                            }
                            f = Fact {
                                length: longest,
                                coords: chosen,
                            };
                        }
                    } else {
                        let _ = inspect(
                            &body.plan,
                            &[Fact::default()],
                            path,
                            optional,
                            can_fold,
                            limit,
                            max_ops,
                            work_limit,
                            stored,
                            folds,
                            work,
                            attempts,
                        )?;
                        if let (Some(cc), Some(ic)) = (&count.coords, &initial.coords) {
                            if cc.len() == 1 {
                                let mut k = cc[0];
                                if !op.buf.is_empty() {
                                    if let Some(power) = stored.get(&op.buf) {
                                        let p0 = power.shape[0] as u64;
                                        if k >= p0 {
                                            let cyc = op.cycle as u64;
                                            k = cyc + (k - cyc) % (p0 - cyc);
                                        }
                                        let width = power.shape[1] as u64;
                                        let cols: SmallSet<u64> = ic.iter().copied().collect();
                                        let out: Vec<u64> = power
                                            .entries
                                            .iter()
                                            .copied()
                                            .filter(|&(ix, _)| {
                                                ix / (width * width) == k
                                                    && cols.contains(&(ix % width))
                                            })
                                            .map(|(ix, _)| (ix / width) % width)
                                            .collect();
                                        f = Fact {
                                            length: None,
                                            coords: Some(out),
                                        };
                                    }
                                } else {
                                    let mut cur = initial.clone();
                                    for _ in 0..k {
                                        cur = inspect(
                                            &body.plan,
                                            &[cur],
                                            path,
                                            true,
                                            can_fold,
                                            limit,
                                            max_ops,
                                            work_limit,
                                            stored,
                                            folds,
                                            work,
                                            attempts,
                                        )?;
                                        if cur.coords.is_none() {
                                            break;
                                        }
                                    }
                                    f = cur;
                                }
                            }
                        }
                    }
                    path.pop();
                    path.pop();
                }
                _ => {}
            }

            if let Some(ref cs) = f.coords {
                let uniq: SmallSet<u64> = cs.iter().copied().collect();
                if uniq.len() != cs.len() {
                    f.coords = None;
                }
            }

            if can_fold
                && is_closed
                && op.ty.as_ref() != Some(&Type::Nat)
                && matches!(op.tag.as_str(), "IfRegion" | "Unfold" | "Einsum")
            {
                if let Some(ref cs) = f.coords {
                    let mut p = path.clone();
                    p.push(idx);
                    folds.insert(OpPath(p), cs.clone());
                }
            }

            if let Some(len) = f.length {
                if len > limit {
                    return Err(RumError::layout(
                        "R0404",
                        crate::diag::diag_msg!(
                            "{} needs {} Nat coordinates, budget {}",
                            op.tag,
                            len,
                            limit
                        ),
                        "Raise max_nat_support or reduce the count.",
                    ));
                }
            }
            facts.push(f);
        }

        Ok(facts.pop().unwrap_or_default())
    }

    let mut path = Vec::new();
    let result = inspect(
        &raw.plan,
        &[],
        &mut path,
        false,
        can_fold,
        limit,
        max_ops,
        work_limit,
        &stored,
        &mut folds,
        &mut work,
        &mut attempts,
    )?;

    if raw.output.ty == Type::Nat && raw.inputs.is_empty() {
        if raw.holes.is_empty() || result.length.is_some() {
            let len = result.length.ok_or_else(|| {
                RumError::lir_violation("unknown support for a closed Nat result")
            })?;
            raw.nat_output_support = Some(len);
        } else {
            return Ok(raw);
        }
    }

    if folds.is_empty() {
        return Ok(raw);
    }

    let mut all_bufs = stored;
    let mut folded_order: Vec<Buffer> = Vec::new();
    fn prune_scope(
        plan: &[Op],
        path: &mut Vec<usize>,
        folds: &SmallMap<OpPath, Vec<u64>>,
        all_bufs: &mut SmallMap<String, Buffer>,
        folded_order: &mut Vec<Buffer>,
    ) -> Vec<Op> {
        let mut live: SmallSet<usize> = SmallSet::new();
        if !plan.is_empty() {
            live.insert(plan.len() - 1);
        }
        for i in (0..plan.len()).rev() {
            if live.contains(&i) {
                let mut p = path.clone();
                p.push(i);
                if !folds.contains_key(&OpPath(p)) {
                    for &j in &plan[i].args {
                        live.insert(j as usize);
                    }
                }
            }
        }
        let mut remap: SmallMap<usize, i64> = SmallMap::new();
        let mut kept: Vec<Op> = Vec::new();
        for (i, original) in plan.iter().enumerate() {
            if !live.contains(&i) {
                continue;
            }
            let new_idx = kept.len() as i64;
            remap.insert(i, new_idx);
            let mut p = path.clone();
            p.push(i);
            if let Some(coords) = folds.get(&OpPath(p)) {
                let name = format!("folded_{}", all_bufs.len());
                let mut sorted_c = coords.clone();
                sorted_c.sort_unstable();
                let entries = sorted_c.into_iter().map(|j| (j, 1)).collect();
                let buf = Buffer {
                    name: name.clone(),
                    shape: original.shape.clone(),
                    entries,
                };
                folded_order.push(buf.clone());
                all_bufs.insert(name.clone(), buf);
                let mut op =
                    Op::simple("ConstTensor", Vec::new(), original.shape.clone()).with_buf(name);
                op.ty = original.ty.clone();
                kept.push(op);
            } else {
                let mut op = original.clone();
                op.args = op.args.iter().map(|&j| remap[&(j as usize)]).collect();
                path.push(i);
                for (bi, branch) in op.branches.iter_mut().enumerate() {
                    path.push(bi);
                    let new_plan = prune_scope(&branch.plan, path, folds, all_bufs, folded_order);
                    path.pop();
                    branch.result = (new_plan.len() as i64) - 1;
                    branch.plan = new_plan;
                }
                path.pop();
                kept.push(op);
            }
        }
        kept
    }

    let mut prune_path = Vec::new();
    let new_plan = prune_scope(
        &raw.plan,
        &mut prune_path,
        &folds,
        &mut all_bufs,
        &mut folded_order,
    );

    let mut used_names: SmallSet<String> = SmallSet::new();
    fn collect_bufs(plan: &[Op], out: &mut SmallSet<String>) {
        for op in plan {
            if !op.buf.is_empty() {
                out.insert(op.buf.clone());
            }
            for b in &op.branches {
                collect_bufs(&b.plan, out);
            }
        }
    }
    collect_bufs(&new_plan, &mut used_names);

    let mut total_elems: u64 = 0;
    let mut new_bufs: Vec<Buffer> = Vec::new();
    let mut seen_buf: SmallSet<String> = SmallSet::new();
    for b in &raw.buffers {
        if used_names.contains(&b.name) && seen_buf.insert(b.name.clone()) {
            total_elems = total_elems.saturating_add(checked_prod_u64(&b.shape)?);
            new_bufs.push(b.clone());
        }
    }
    for b in &folded_order {
        if used_names.contains(&b.name) && seen_buf.insert(b.name.clone()) {
            total_elems = total_elems.saturating_add(checked_prod_u64(&b.shape)?);
            new_bufs.push(b.clone());
        }
    }
    if total_elems > dense {
        return Ok(raw);
    }
    let optimized = Layout {
        plan: new_plan,
        buffers: new_bufs,
        ..raw
    };
    if seal {
        seal_and_verify(optimized)
    } else {
        verify_lir_unsealed(&optimized)?;
        Ok(optimized)
    }
}
