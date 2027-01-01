use crate::diag::RumError;
use crate::smallmap::{SmallMap, SmallSet};
use crate::tir::{NodeId, TirKind, TirNode, TypedProgram};
use crate::types::{CtxArena, CtxId, Type, TypeArena, TypeId};
use crate::verify::{verify_tir, verify_tir_fragment_inner};

type ArenaKey = (TirKind, TypeId, Option<u32>, Vec<u32>, Option<u32>);
type MemoKey = (u32, Vec<(u32, u32)>);
type SpendFn<'a> = &'a mut dyn FnMut(NodeId, &[TirNode]) -> Result<(), RumError>;

pub type VerifyHook<'a> = &'a mut dyn FnMut(
    &TypedProgram,
    NodeId,
    &Type,
    &[u32],
    &std::collections::BTreeMap<u32, (String, Type)>,
) -> Result<(), RumError>;

pub fn normalize(
    program: &TypedProgram,
    max_plan_ops: u64,
    max_dense_elems: u64,
) -> Result<TypedProgram, RumError> {
    normalize_with_hook(program, max_plan_ops, max_dense_elems, None)
}

pub fn normalize_with_hook(
    program: &TypedProgram,
    max_plan_ops: u64,
    max_dense_elems: u64,
    mut on_verify: Option<VerifyHook<'_>>,
) -> Result<TypedProgram, RumError> {
    verify_tir(program)?;

    let mut nodes: Vec<TirNode> = program.nodes.clone();
    let mut types: TypeArena = program.types.clone();
    let mut contexts: CtxArena = program.contexts.clone();

    let mut snapshot = TypedProgram {
        name: program.name.clone(),
        ty: program.ty,
        root: program.root,
        source: program.source.clone(),
        filename: program.filename.clone(),
        types: TypeArena::default(),
        contexts: CtxArena::default(),
        nodes: Vec::new(),
        shared: std::collections::BTreeSet::new(),
        externs: program.externs.clone(),
    };

    let mut names: SmallMap<u32, String> = SmallMap::new();
    let mut binder_order: Vec<u32> = Vec::new();
    let mut binder_types: SmallMap<u32, Type> = SmallMap::new();
    let mut reserved: SmallSet<String> = program.externs.iter().map(|h| h.name.clone()).collect();
    let mut visited_src: SmallSet<u32> = SmallSet::new();
    let mut pending = vec![program.root];
    let mut max_orig_id = 0u32;

    while let Some(nid) = pending.pop() {
        if !visited_src.insert(nid.0) {
            continue;
        }
        if nid.0 > max_orig_id {
            max_orig_id = nid.0;
        }
        let node = &program.nodes[nid.0 as usize];
        for &c in node.children.iter().rev() {
            pending.push(c);
        }
        if matches!(node.kind, TirKind::Fun | TirKind::Iter) {
            if let (Some(b), Some(name)) = (node.binder, &node.name) {
                if !names.contains_key(&b) {
                    binder_order.push(b);
                }
                names.insert(b, name.clone());
                let param_ty = if node.kind == TirKind::Fun {
                    program
                        .ty_of(node.ty)
                        .and_then(|t| t.as_fun())
                        .map(|(a, _)| a.clone())
                } else {
                    program.ty_of(node.ty).cloned()
                };
                if let Some(pt) = param_ty {
                    binder_types.insert(b, pt);
                }
                reserved.insert(name.clone());
            }
        }
    }

    let mut assigned: SmallSet<String> = SmallSet::new();
    for b in binder_order {
        if let Some(cur_name) = names.get(&b).cloned() {
            let final_name = if assigned.contains(&cur_name) {
                let mut cand = format!("_rum{b}");
                while reserved.contains(&cand) {
                    cand.push('_');
                }
                reserved.insert(cand.clone());
                cand
            } else {
                cur_name
            };
            assigned.insert(final_name.clone());
            names.insert(b, final_name);
        }
    }

    let mut fresh = names
        .keys()
        .copied()
        .max()
        .map(|m| m.saturating_add(1))
        .unwrap_or(0);
    let mut work: u64 = 0;
    let mut arena: SmallMap<ArenaKey, NodeId> = SmallMap::new();
    let mut memo: SmallMap<MemoKey, NodeId> = SmallMap::new();
    let mut reductions: SmallMap<(u32, u32, u32), NodeId> = SmallMap::new();
    let mut growth: SmallMap<u32, u64> = SmallMap::new();
    let mut opaque: SmallSet<u32> = SmallSet::new();
    let mut shared: SmallSet<u32> = SmallSet::new();

    let mut spend = |site: NodeId, nodes_ref: &[TirNode]| -> Result<(), RumError> {
        work = work.saturating_add(1);
        *growth.get_or_insert_with(site.0, || 0) += 1;
        if work > max_plan_ops {
            let largest_id = growth
                .iter()
                .max_by_key(|&(&id, &c)| (c, std::cmp::Reverse(id)))
                .map(|(&id, _)| id)
                .unwrap_or(site.0);
            let largest = &nodes_ref[largest_id as usize];
            return Err(RumError::layout_with_span(
                "R0405",
                crate::diag::diag_msg!(
                    "{}: normalization needs at least {} ops, budget {}; most growth at {} node {}",
                    program.name,
                    work,
                    max_plan_ops,
                    largest.kind.as_str(),
                    largest.id.0
                ),
                largest.span.clone(),
                "Pass the function as an input or raise max_plan_ops.",
            ));
        }
        Ok(())
    };

    #[allow(clippy::too_many_arguments)]
    let emit = |site: NodeId,
                kind: TirKind,
                ty_id: TypeId,
                children: Vec<NodeId>,
                binder: Option<u32>,
                nodes: &mut Vec<TirNode>,
                types: &mut TypeArena,
                contexts: &mut CtxArena,
                names: &SmallMap<u32, String>,
                arena: &mut SmallMap<ArenaKey, NodeId>,
                memo: &mut SmallMap<MemoKey, NodeId>,
                opaque: &mut SmallSet<u32>,
                spend: SpendFn<'_>|
     -> Result<NodeId, RumError> {
        let prov = if matches!(
            kind,
            TirKind::App
                | TirKind::If
                | TirKind::Succ
                | TirKind::Iter
                | TirKind::Numeral
                | TirKind::Extern
        ) {
            Some(site.0)
        } else {
            None
        };
        let child_ids: Vec<u32> = children.iter().map(|c| c.0).collect();
        let key = (kind, ty_id, binder, child_ids, prov);
        if let Some(&existing) = arena.get(&key) {
            return Ok(existing);
        }
        spend(site, nodes)?;
        let site_span = nodes[site.0 as usize].span.clone();
        let site_name = nodes[site.0 as usize].name.clone();
        let ty = types.get(ty_id).cloned().unwrap_or(Type::Bool);

        let ctx_vec: Vec<u32> = match kind {
            TirKind::Var => {
                if let Some(b) = binder {
                    vec![b]
                } else {
                    Vec::new()
                }
            }
            TirKind::Fun => {
                let b = binder.ok_or_else(|| {
                    RumError::ir_violation(
                        site.0 as u64,
                        site_span.clone(),
                        "invalid normalized binder",
                    )
                })?;
                let body = &nodes[children[0].0 as usize];
                let body_ty = types.get(body.ty);
                let body_ctx = contexts.get(body.ctx).unwrap_or(&[]);
                if !body_ctx.contains(&b) || ty.as_fun().map(|(_, r)| r) != body_ty {
                    return Err(RumError::ir_violation(
                        site.0 as u64,
                        site_span.clone(),
                        "invalid normalized binder",
                    ));
                }
                body_ctx.iter().copied().filter(|&k| k != b).collect()
            }
            TirKind::Succ => contexts
                .get(nodes[children[0].0 as usize].ctx)
                .unwrap_or(&[])
                .to_vec(),
            TirKind::Iter => {
                let b = binder.ok_or_else(|| {
                    RumError::ir_violation(
                        site.0 as u64,
                        site_span.clone(),
                        "invalid normalized iteration",
                    )
                })?;
                let count_ctx = contexts
                    .get(nodes[children[0].0 as usize].ctx)
                    .unwrap_or(&[]);
                let base_ctx = contexts
                    .get(nodes[children[1].0 as usize].ctx)
                    .unwrap_or(&[]);
                let step_ctx = contexts
                    .get(nodes[children[2].0 as usize].ctx)
                    .unwrap_or(&[]);
                if step_ctx != [b] || !disjoint_sorted(count_ctx, base_ctx) {
                    return Err(RumError::ir_violation(
                        site.0 as u64,
                        site_span.clone(),
                        "invalid normalized iteration",
                    ));
                }
                merge_sorted(count_ctx, base_ctx)
            }
            TirKind::App | TirKind::If => {
                let left = &nodes[children[0].0 as usize];
                let right = &nodes[children[1].0 as usize];
                let left_ty = types.get(left.ty);
                let right_ty = types.get(right.ty);
                let left_ctx = contexts.get(left.ctx).unwrap_or(&[]);
                let right_ctx = contexts.get(right.ctx).unwrap_or(&[]);
                if kind == TirKind::If {
                    let other = &nodes[children[2].0 as usize];
                    let other_ty = types.get(other.ty);
                    let other_ctx = contexts.get(other.ctx).unwrap_or(&[]);
                    if left_ty != Some(&Type::Bool)
                        || right_ty != Some(&ty)
                        || other_ty != Some(&ty)
                        || right_ctx != other_ctx
                    {
                        return Err(RumError::ir_violation(
                            site.0 as u64,
                            site_span.clone(),
                            "invalid normalized conditional",
                        ));
                    }
                } else {
                    let ok = left_ty
                        .and_then(|t| t.as_fun())
                        .map(|(dom, cod)| Some(dom) == right_ty && cod == &ty)
                        .unwrap_or(false);
                    if !ok {
                        return Err(RumError::ir_violation(
                            site.0 as u64,
                            site_span.clone(),
                            "invalid normalized application",
                        ));
                    }
                }
                if !disjoint_sorted(left_ctx, right_ctx) {
                    return Err(RumError::ir_violation(
                        site.0 as u64,
                        site_span.clone(),
                        "normalization would duplicate a binder",
                    ));
                }
                merge_sorted(left_ctx, right_ctx)
            }
            _ => Vec::new(),
        };

        let ctx_id: CtxId = contexts.intern_sorted(ctx_vec);
        let result_id = NodeId(nodes.len() as u32);
        let node_name = if let Some(b) = binder {
            names.get(&b).cloned()
        } else if matches!(kind, TirKind::Numeral | TirKind::Extern) {
            site_name
        } else {
            None
        };
        let is_opaque = kind == TirKind::Extern || children.iter().any(|c| opaque.contains(&c.0));
        nodes.push(TirNode {
            id: result_id,
            kind,
            ty: ty_id,
            ctx: ctx_id,
            span: site_span,
            binder,
            name: node_name,
            children,
        });
        if is_opaque {
            opaque.insert(result_id.0);
        }
        arena.insert(key, result_id);
        memo.insert((result_id.0, Vec::new()), result_id);
        Ok(result_id)
    };

    enum Task {
        Visit(NodeId, Vec<(u32, NodeId)>),
        Assemble(NodeId, Option<u32>),
        Apply(NodeId, NodeId, NodeId),
        Join(NodeId, NodeId),
        Remember((u32, Vec<(u32, u32)>)),
        RememberApp((u32, u32, u32), NodeId, NodeId, NodeId, bool),
    }

    let mut tasks = vec![Task::Visit(program.root, Vec::new())];
    let mut values: Vec<NodeId> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(nid, raw_env) => {
                let n_ctx = contexts.get(nodes[nid.0 as usize].ctx).unwrap_or(&[]);
                let env: Vec<(u32, NodeId)> = raw_env
                    .into_iter()
                    .filter(|(b, _)| n_ctx.binary_search(b).is_ok())
                    .collect();
                let key = (
                    nid.0,
                    env.iter().map(|&(b, v)| (b, v.0)).collect::<Vec<_>>(),
                );
                if let Some(&cached) = memo.get(&key) {
                    values.push(cached);
                    continue;
                }
                tasks.push(Task::Remember(key));
                let n_kind = nodes[nid.0 as usize].kind;
                let mut binder = nodes[nid.0 as usize].binder;
                if n_kind == TirKind::Var && !env.is_empty() {
                    values.push(env[0].1);
                    continue;
                }
                let mut child_env = env;
                if matches!(n_kind, TirKind::Fun | TirKind::Iter) && !child_env.is_empty() {
                    if let Some(old_b) = binder {
                        let new_b = fresh;
                        fresh = fresh.saturating_add(1);
                        let mut new_name = format!("_rum{new_b}");
                        while reserved.contains(&new_name) {
                            new_name.push('_');
                        }
                        reserved.insert(new_name.clone());
                        names.insert(new_b, new_name);
                        if let Some(old_ty) = binder_types.get(&old_b).cloned() {
                            binder_types.insert(new_b, old_ty);
                        }
                        let new_var_ty = binder_types.get(&new_b).cloned().unwrap_or(Type::Bool);
                        let var_ty_id = types.intern(new_var_ty);
                        let new_var = emit(
                            nid,
                            TirKind::Var,
                            var_ty_id,
                            Vec::new(),
                            Some(new_b),
                            &mut nodes,
                            &mut types,
                            &mut contexts,
                            &names,
                            &mut arena,
                            &mut memo,
                            &mut opaque,
                            &mut spend,
                        )?;
                        let n_children = nodes[nid.0 as usize].children.clone();
                        binder = Some(new_b);
                        if n_kind == TirKind::Iter {
                            tasks.push(Task::Assemble(nid, binder));
                            tasks.push(Task::Visit(n_children[2], vec![(old_b, new_var)]));
                            tasks.push(Task::Visit(n_children[1], child_env.clone()));
                            tasks.push(Task::Visit(n_children[0], child_env));
                            continue;
                        }
                        child_env.push((old_b, new_var));
                    }
                }
                let n_children = nodes[nid.0 as usize].children.clone();
                tasks.push(Task::Assemble(nid, binder));
                if n_kind == TirKind::Iter {
                    tasks.push(Task::Visit(n_children[2], Vec::new()));
                    tasks.push(Task::Visit(n_children[1], child_env.clone()));
                    tasks.push(Task::Visit(n_children[0], child_env));
                } else {
                    for &c in n_children.iter().rev() {
                        tasks.push(Task::Visit(c, child_env.clone()));
                    }
                }
            }
            Task::Assemble(nid, binder) => {
                let count = nodes[nid.0 as usize].children.len();
                let start = values.len() - count;
                let args: Vec<NodeId> = values.drain(start..).collect();
                let n_kind = nodes[nid.0 as usize].kind;
                let n_ty = nodes[nid.0 as usize].ty;
                if n_kind == TirKind::App {
                    tasks.push(Task::Apply(nid, args[0], args[1]));
                } else {
                    let res = emit(
                        nid,
                        n_kind,
                        n_ty,
                        args,
                        binder,
                        &mut nodes,
                        &mut types,
                        &mut contexts,
                        &names,
                        &mut arena,
                        &mut memo,
                        &mut opaque,
                        &mut spend,
                    )?;
                    values.push(res);
                }
            }
            Task::Apply(site, fn_id, arg_id) => {
                let pair = (fn_id.0, arg_id.0, site.0);
                if let Some(&cached) = reductions.get(&pair) {
                    values.push(cached);
                    continue;
                }
                let fn_kind = nodes[fn_id.0 as usize].kind;
                let fn_binder = nodes[fn_id.0 as usize].binder;
                let fn_ty = types
                    .get(nodes[fn_id.0 as usize].ty)
                    .cloned()
                    .unwrap_or(Type::Bool);
                let beta = fn_kind == TirKind::Fun && fn_binder.is_some();
                let commute = fn_kind == TirKind::If
                    && (opaque.contains(&fn_id.0) || fn_ty.too_large(max_dense_elems));
                tasks.push(Task::RememberApp(
                    pair,
                    site,
                    fn_id,
                    arg_id,
                    beta || commute,
                ));
                if beta || commute {
                    let arg_kind = nodes[arg_id.0 as usize].kind;
                    let arg_ty = types.get(nodes[arg_id.0 as usize].ty);
                    if matches!(
                        arg_kind,
                        TirKind::App | TirKind::If | TirKind::Succ | TirKind::Iter
                    ) && !arg_ty.map(|t| t.is_fun()).unwrap_or(false)
                    {
                        shared.insert(arg_id.0);
                    }
                }
                if let (true, Some(b)) = (beta, fn_binder) {
                    spend(site, &nodes)?;
                    let body = nodes[fn_id.0 as usize].children[0];
                    tasks.push(Task::Visit(body, vec![(b, arg_id)]));
                } else if commute {
                    spend(site, &nodes)?;
                    let selector = nodes[fn_id.0 as usize].children[0];
                    let yes = nodes[fn_id.0 as usize].children[1];
                    let no = nodes[fn_id.0 as usize].children[2];
                    tasks.push(Task::Join(site, selector));
                    tasks.push(Task::Apply(site, no, arg_id));
                    tasks.push(Task::Apply(site, yes, arg_id));
                } else {
                    let site_ty = nodes[site.0 as usize].ty;
                    let res = emit(
                        site,
                        TirKind::App,
                        site_ty,
                        vec![fn_id, arg_id],
                        None,
                        &mut nodes,
                        &mut types,
                        &mut contexts,
                        &names,
                        &mut arena,
                        &mut memo,
                        &mut opaque,
                        &mut spend,
                    )?;
                    values.push(res);
                }
            }
            Task::Join(site, selector) => {
                if let (Some(no), Some(yes)) = (values.pop(), values.pop()) {
                    let site_ty = nodes[site.0 as usize].ty;
                    let res = emit(
                        site,
                        TirKind::If,
                        site_ty,
                        vec![selector, yes, no],
                        None,
                        &mut nodes,
                        &mut types,
                        &mut contexts,
                        &names,
                        &mut arena,
                        &mut memo,
                        &mut opaque,
                        &mut spend,
                    )?;
                    values.push(res);
                }
            }
            Task::Remember(key) => {
                if let Some(&val) = values.last() {
                    memo.insert(key, val);
                }
            }
            Task::RememberApp(pair, site, fn_id, arg_id, rewritten) => {
                if let Some(&res_id) = values.last() {
                    if rewritten {
                        let fn_ctx = contexts.get(nodes[fn_id.0 as usize].ctx).unwrap_or(&[]);
                        let arg_ctx = contexts.get(nodes[arg_id.0 as usize].ctx).unwrap_or(&[]);
                        let expected = merge_sorted(fn_ctx, arg_ctx);
                        let mut bindings = SmallMap::new();
                        for &b in &expected {
                            if let (Some(n), Some(t)) = (names.get(&b), binder_types.get(&b)) {
                                bindings.insert(b, (n.clone(), t.clone()));
                            }
                        }
                        let site_ty = types
                            .get(nodes[site.0 as usize].ty)
                            .cloned()
                            .unwrap_or(Type::Bool);
                        snapshot.types = std::mem::take(&mut types);
                        snapshot.contexts = std::mem::take(&mut contexts);
                        snapshot.nodes = std::mem::take(&mut nodes);
                        if let Some(hook) = on_verify.as_deref_mut() {
                            let bt: std::collections::BTreeMap<u32, (String, Type)> =
                                bindings.iter().map(|(&k, v)| (k, v.clone())).collect();
                            hook(&snapshot, res_id, &site_ty, &expected, &bt)?;
                        } else {
                            verify_tir_fragment_inner(
                                &snapshot, res_id, &site_ty, &expected, &bindings,
                            )?;
                        }
                        types = std::mem::take(&mut snapshot.types);
                        contexts = std::mem::take(&mut snapshot.contexts);
                        nodes = std::mem::take(&mut snapshot.nodes);
                    }
                    reductions.insert(pair, res_id);
                }
            }
        }
    }

    let root = values.pop().ok_or_else(|| {
        RumError::ir_violation(
            program.root.0 as u64,
            program.nodes[program.root.0 as usize].span.clone(),
            "normalization produced no root",
        )
    })?;
    let orig_root = &program.nodes[program.root.0 as usize];
    let new_root = &nodes[root.0 as usize];
    if types.get(new_root.ty) != program.ty_of(orig_root.ty)
        || contexts.get(new_root.ctx) != program.ctx_of(orig_root.ctx)
    {
        return Err(RumError::ir_violation(
            root.0 as u64,
            new_root.span.clone(),
            "normalization changed the root judgment",
        ));
    }

    let mut reachable: SmallSet<u32> = SmallSet::new();
    let mut todo = vec![root];
    while let Some(nid) = todo.pop() {
        if reachable.insert(nid.0) {
            todo.extend(nodes[nid.0 as usize].children.iter().copied());
        }
    }
    let final_shared: SmallSet<u32> = shared
        .into_iter()
        .filter(|id| reachable.contains(id))
        .collect();
    let result = TypedProgram {
        root,
        types,
        contexts,
        nodes,
        shared: final_shared.into_iter().collect(),
        ..snapshot
    };
    verify_tir(&result)?;
    Ok(result)
}

pub fn expose_inputs(program: &TypedProgram) -> Result<TypedProgram, RumError> {
    let mut prefix: Vec<NodeId> = Vec::new();
    let mut tail = program.root;
    while program.nodes[tail.0 as usize].kind == TirKind::Fun {
        prefix.push(tail);
        tail = program.nodes[tail.0 as usize].children[0];
    }
    let tail_ty = program
        .ty_of(program.nodes[tail.0 as usize].ty)
        .cloned()
        .unwrap_or(Type::Bool);
    if !tail_ty.is_fun() {
        return Ok(program.clone());
    }

    let mut nodes = program.nodes.clone();
    let mut types = program.types.clone();
    let mut contexts = program.contexts.clone();
    let mut seen: SmallSet<u32> = SmallSet::new();
    let mut names: SmallSet<String> = program.externs.iter().map(|h| h.name.clone()).collect();
    let mut binder: u32 = 0;
    let mut todo = vec![program.root];
    while let Some(nid) = todo.pop() {
        if !seen.insert(nid.0) {
            continue;
        }
        let n = &nodes[nid.0 as usize];
        if let Some(b) = n.binder {
            binder = binder.max(b.saturating_add(1));
        }
        if let Some(name) = &n.name {
            names.insert(name.clone());
        }
        todo.extend(n.children.iter().copied());
    }

    let tail_span = nodes[tail.0 as usize].span.clone();
    let mut params: Vec<(TypeId, u32, String)> = Vec::new();
    let mut current = tail;
    loop {
        let cur_ty = types
            .get(nodes[current.0 as usize].ty)
            .cloned()
            .unwrap_or(Type::Bool);
        let Some((dom, cod)) = cur_ty.as_fun() else {
            break;
        };
        let mut name = format!("arg{}", prefix.len() + params.len());
        while names.contains(&name) {
            name.push('_');
        }
        names.insert(name.clone());
        let cur_ty_id = nodes[current.0 as usize].ty;
        let dom_id = types.intern(dom.clone());
        let cod_id = types.intern(cod.clone());
        params.push((cur_ty_id, binder, name.clone()));

        let arg_ctx_id = contexts.intern(vec![binder]);
        let arg_id = NodeId(nodes.len() as u32);
        nodes.push(TirNode {
            id: arg_id,
            kind: TirKind::Var,
            ty: dom_id,
            ctx: arg_ctx_id,
            span: tail_span.clone(),
            binder: Some(binder),
            name: Some(name),
            children: Vec::new(),
        });

        let mut app_ctx = contexts
            .get(nodes[current.0 as usize].ctx)
            .unwrap_or(&[])
            .to_vec();
        app_ctx.push(binder);
        let app_ctx_id = contexts.intern(app_ctx);
        let app_id = NodeId(nodes.len() as u32);
        nodes.push(TirNode {
            id: app_id,
            kind: TirKind::App,
            ty: cod_id,
            ctx: app_ctx_id,
            span: tail_span.clone(),
            binder: None,
            name: None,
            children: vec![current, arg_id],
        });
        current = app_id;
        binder = binder.saturating_add(1);
    }

    for (ty_id, slot, name) in params.into_iter().rev() {
        let cur_ctx: Vec<u32> = contexts
            .get(nodes[current.0 as usize].ctx)
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&b| b != slot)
            .collect();
        let ctx_id = contexts.intern_sorted(cur_ctx);
        let fun_id = NodeId(nodes.len() as u32);
        nodes.push(TirNode {
            id: fun_id,
            kind: TirKind::Fun,
            ty: ty_id,
            ctx: ctx_id,
            span: tail_span.clone(),
            binder: Some(slot),
            name: Some(name),
            children: vec![current],
        });
        current = fun_id;
    }

    let mut root = current;
    for parent_id in prefix.into_iter().rev() {
        let mut parent = nodes[parent_id.0 as usize].clone();
        let new_id = NodeId(nodes.len() as u32);
        parent.id = new_id;
        parent.children = vec![root];
        nodes.push(parent);
        root = new_id;
    }

    let result = TypedProgram {
        name: program.name.clone(),
        ty: program.ty,
        root,
        source: program.source.clone(),
        filename: program.filename.clone(),
        types,
        contexts,
        nodes,
        shared: program.shared.clone(),
        externs: program.externs.clone(),
    };
    verify_tir(&result)?;
    Ok(result)
}

pub fn multilinear_slots(program: &TypedProgram) -> Result<Vec<usize>, RumError> {
    verify_tir(program)?;
    if program.externs.is_empty() {
        let mut width = 0usize;
        let mut cur = program.root_ty();
        while let Some(t) = cur.and_then(|t| t.as_fun()).map(|(_, r)| r) {
            width += 1;
            cur = Some(t);
        }
        return Ok((0..width).collect());
    }
    let exposed = expose_inputs(program)?;
    let norm = normalize(&exposed, 1 << 20, 1 << 24)?;
    let mut body = norm.root;
    let mut inputs: Vec<u32> = Vec::new();
    while norm.nodes[body.0 as usize].kind == TirKind::Fun {
        if let Some(b) = norm.nodes[body.0 as usize].binder {
            inputs.push(b);
        }
        body = norm.nodes[body.0 as usize].children[0];
    }

    let mut origins: SmallMap<u32, Vec<u32>> = SmallMap::new();
    let mut pending: Vec<u32> = Vec::new();
    let mut seen: SmallSet<u32> = SmallSet::new();
    let mut stack = vec![body];
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid.0) {
            continue;
        }
        let n = &norm.nodes[nid.0 as usize];
        if n.kind == TirKind::Iter {
            if let Some(b) = n.binder {
                let base_ctx = norm
                    .ctx_of(norm.nodes[n.children[1].0 as usize].ctx)
                    .unwrap_or(&[]);
                origins.insert(b, base_ctx.to_vec());
            }
        }
        if n.kind == TirKind::App && norm.nodes[n.children[0].0 as usize].kind == TirKind::Extern {
            let arg_ctx = norm
                .ctx_of(norm.nodes[n.children[1].0 as usize].ctx)
                .unwrap_or(&[]);
            pending.extend_from_slice(arg_ctx);
        }
        stack.extend(n.children.iter().copied());
    }
    let mut exempt: SmallSet<u32> = SmallSet::new();
    while let Some(key) = pending.pop() {
        if exempt.insert(key) {
            if let Some(orig) = origins.get(&key) {
                pending.extend_from_slice(orig);
            }
        }
    }
    Ok(inputs
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| if exempt.contains(&b) { None } else { Some(i) })
        .collect())
}

fn disjoint_sorted(a: &[u32], b: &[u32]) -> bool {
    let mut ai = a.iter();
    let mut bi = b.iter();
    let (Some(mut av), Some(mut bv)) = (ai.next(), bi.next()) else {
        return true;
    };
    loop {
        match av.cmp(bv) {
            std::cmp::Ordering::Equal => return false,
            std::cmp::Ordering::Less => match ai.next() {
                Some(v) => av = v,
                None => return true,
            },
            std::cmp::Ordering::Greater => match bi.next() {
                Some(v) => bv = v,
                None => return true,
            },
        }
    }
}

fn merge_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut ai = a.iter().copied();
    let mut bi = b.iter().copied();
    let (mut next_a, mut next_b) = (ai.next(), bi.next());
    while let (Some(av), Some(bv)) = (next_a, next_b) {
        match av.cmp(&bv) {
            std::cmp::Ordering::Less => {
                out.push(av);
                next_a = ai.next();
            }
            std::cmp::Ordering::Greater => {
                out.push(bv);
                next_b = bi.next();
            }
            std::cmp::Ordering::Equal => {
                out.push(av);
                next_a = ai.next();
                next_b = bi.next();
            }
        }
    }
    if let Some(av) = next_a {
        out.push(av);
        out.extend(ai);
    }
    if let Some(bv) = next_b {
        out.push(bv);
        out.extend(bi);
    }
    out
}
