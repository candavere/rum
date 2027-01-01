use crate::diag::RumError;
use crate::lexer::{is_ascii_decimal, is_identifier, parse_u32_ascii};
use crate::smallmap::{SmallMap, SmallSet};
use crate::tir::{NodeId, TirKind, TypedProgram};
use crate::types::Type;
use std::collections::BTreeMap;

pub fn verify_tir(p: &TypedProgram) -> Result<(), RumError> {
    let empty: SmallMap<u32, (String, Type)> = SmallMap::new();
    verify_tir_fragment_inner(
        p,
        p.root,
        p.root_ty().ok_or_else(|| {
            RumError::ir_violation(
                p.root.0 as u64,
                crate::diag::Span::new(&p.filename, 0, 0),
                "missing root type",
            )
        })?,
        &[],
        &empty,
    )?;
    if !p.shared.is_empty() {
        let mut reachable = SmallSet::new();
        let mut stack = vec![p.root];
        while let Some(nid) = stack.pop() {
            if reachable.insert(nid.0) {
                if let Some(node) = p.node(nid) {
                    stack.extend(node.children.iter().copied());
                }
            }
        }
        for &sid in &p.shared {
            if !reachable.contains(&sid) {
                let span = p
                    .root_node()
                    .map(|n| n.span.clone())
                    .unwrap_or_else(|| crate::diag::Span::new(&p.filename, 0, 0));
                return Err(RumError::ir_violation(
                    p.root.0 as u64,
                    span,
                    "shared node is not reachable",
                ));
            }
        }
    }
    Ok(())
}

pub fn verify_tir_fragment(
    p: &TypedProgram,
    root: NodeId,
    expected_ty: &Type,
    expected_ctx: &[u32],
    bindings: &BTreeMap<u32, (String, Type)>,
) -> Result<(), RumError> {
    let small: SmallMap<u32, (String, Type)> =
        bindings.iter().map(|(&k, v)| (k, v.clone())).collect();
    verify_tir_fragment_inner(p, root, expected_ty, expected_ctx, &small)
}

pub(crate) fn verify_tir_fragment_inner(
    p: &TypedProgram,
    root: NodeId,
    expected_ty: &Type,
    expected_ctx: &[u32],
    bindings: &SmallMap<u32, (String, Type)>,
) -> Result<(), RumError> {
    let end = p.source.len();
    let root_node = p.node(root).ok_or_else(|| {
        RumError::ir_violation(
            root.0 as u64,
            crate::diag::Span::new(&p.filename, 0, 0),
            "invalid node id",
        )
    })?;
    let root_ty = p.ty_of(root_node.ty).ok_or_else(|| {
        RumError::ir_violation(root.0 as u64, root_node.span.clone(), "invalid type id")
    })?;
    let root_ctx = p.ctx_of(root_node.ctx).ok_or_else(|| {
        RumError::ir_violation(root.0 as u64, root_node.span.clone(), "invalid ctx id")
    })?;
    let binding_keys: SmallSet<u32> = bindings.keys().copied().collect();
    let expected_set: SmallSet<u32> = expected_ctx.iter().copied().collect();
    if root_ty != expected_ty || root_ctx != expected_ctx || binding_keys != expected_set {
        return Err(RumError::ir_violation(
            root.0 as u64,
            root_node.span.clone(),
            "root judgment does not match its declared context or type",
        ));
    }

    let mut externs: SmallMap<&str, Type> = SmallMap::new();
    for h in &p.externs {
        if !is_identifier(&h.name) || externs.contains_key(h.name.as_str()) {
            return Err(RumError::ir_violation(
                root.0 as u64,
                root_node.span.clone(),
                "invalid or duplicate extern declaration",
            ));
        }
        externs.insert(
            h.name.as_str(),
            Type::fun(h.in_type.clone(), h.out_type.clone()),
        );
    }

    let mut scope: SmallMap<u32, (String, Type)> = bindings.clone();
    let mut names: SmallSet<String> = bindings.values().map(|(n, _)| n.clone()).collect();
    for k in externs.keys() {
        names.insert((*k).to_string());
    }
    let mut binders: SmallSet<u32> = binding_keys.into_iter().collect();
    let mut verified: SmallSet<u32> = SmallSet::new();
    let mut active: SmallSet<u32> = SmallSet::new();

    enum Action {
        Enter(NodeId),
        BindStep(NodeId),
        Exit(NodeId),
    }

    let mut work = vec![Action::Enter(root)];
    while let Some(action) = work.pop() {
        match action {
            Action::Exit(nid) => {
                active.remove(&nid.0);
                if let Some(n) = p.node(nid) {
                    if matches!(n.kind, TirKind::Fun | TirKind::Iter) {
                        if let Some(b) = n.binder {
                            scope.remove(&b);
                        }
                        if let Some(name) = &n.name {
                            names.remove(name);
                        }
                    }
                }
            }
            Action::BindStep(nid) => {
                let n = p.node(nid).ok_or_else(|| {
                    RumError::ir_violation(
                        nid.0 as u64,
                        crate::diag::Span::new(&p.filename, 0, 0),
                        "invalid node id",
                    )
                })?;
                if let (Some(b), Some(name), Some(ty)) = (n.binder, &n.name, p.ty_of(n.ty)) {
                    names.insert(name.clone());
                    scope.insert(b, (name.clone(), ty.clone()));
                    work.push(Action::Enter(n.children[2]));
                }
            }
            Action::Enter(nid) => {
                let n = p.node(nid).ok_or_else(|| {
                    RumError::ir_violation(
                        nid.0 as u64,
                        crate::diag::Span::new(&p.filename, 0, 0),
                        "invalid node id",
                    )
                })?;
                if active.contains(&nid.0) {
                    return Err(RumError::ir_violation(
                        nid.0 as u64,
                        n.span.clone(),
                        "invalid node id or cycle",
                    ));
                }
                if n.span.filename != p.filename || n.span.start >= n.span.end || n.span.end > end {
                    return Err(RumError::ir_violation(
                        nid.0 as u64,
                        n.span.clone(),
                        "span outside source",
                    ));
                }
                let n_ctx = p.ctx_of(n.ctx).ok_or_else(|| {
                    RumError::ir_violation(nid.0 as u64, n.span.clone(), "invalid ctx id")
                })?;
                for (i, &b) in n_ctx.iter().enumerate() {
                    if !scope.contains_key(&b) || (i > 0 && n_ctx[i - 1] >= b) {
                        return Err(RumError::ir_violation(
                            nid.0 as u64,
                            n.span.clone(),
                            "context is not a sorted set of in-scope binders",
                        ));
                    }
                }
                if verified.contains(&nid.0) {
                    continue;
                }
                verified.insert(nid.0);
                active.insert(nid.0);
                work.push(Action::Exit(nid));

                if n.kind.arity() != n.children.len() {
                    return Err(RumError::ir_violation(
                        nid.0 as u64,
                        n.span.clone(),
                        "unknown node kind or wrong arity",
                    ));
                }
                let n_ty = p.ty_of(n.ty).ok_or_else(|| {
                    RumError::ir_violation(nid.0 as u64, n.span.clone(), "invalid type id")
                })?;

                match n.kind {
                    TirKind::Var | TirKind::Fun | TirKind::Iter => {
                        let valid_name = n.name.as_deref().map(is_identifier).unwrap_or(false);
                        if n.binder.is_none() || !valid_name {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "bad binder",
                            ));
                        }
                    }
                    TirKind::Numeral => {
                        let valid = n.binder.is_none()
                            && n.name
                                .as_deref()
                                .map(|s| {
                                    is_ascii_decimal(s)
                                        && s.len() <= 10
                                        && parse_u32_ascii(s).is_some()
                                })
                                .unwrap_or(false);
                        if !valid {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid numeral",
                            ));
                        }
                    }
                    TirKind::Extern => {
                        let ok = n.binder.is_none()
                            && n.name
                                .as_deref()
                                .and_then(|name| externs.get(name))
                                .map(|t| t == n_ty)
                                .unwrap_or(false)
                            && n_ctx.is_empty();
                        if !ok {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "extern does not match its declaration",
                            ));
                        }
                        continue;
                    }
                    _ => {
                        if n.binder.is_some() || n.name.is_some() {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "unexpected binder metadata",
                            ));
                        }
                    }
                }

                match n.kind {
                    TirKind::Var => {
                        let b = n.binder.unwrap_or(u32::MAX);
                        let name = n.name.as_deref().unwrap_or("");
                        let ok = scope
                            .get(&b)
                            .map(|(sn, st)| sn == name && st == n_ty)
                            .unwrap_or(false)
                            && n_ctx == [b];
                        if !ok {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "variable does not match its binding",
                            ));
                        }
                    }
                    TirKind::True | TirKind::False => {
                        if *n_ty != Type::Bool || !n_ctx.is_empty() {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid Boolean literal",
                            ));
                        }
                    }
                    TirKind::Zero | TirKind::Numeral => {
                        if *n_ty != Type::Nat || !n_ctx.is_empty() {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid natural",
                            ));
                        }
                    }
                    TirKind::Succ => {
                        let child = p.node(n.children[0]).ok_or_else(|| {
                            RumError::ir_violation(nid.0 as u64, n.span.clone(), "invalid child")
                        })?;
                        let c_ty = p.ty_of(child.ty);
                        let c_ctx = p.ctx_of(child.ctx);
                        if *n_ty != Type::Nat || c_ty != Some(&Type::Nat) || c_ctx != Some(n_ctx) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid successor",
                            ));
                        }
                    }
                    TirKind::Iter => {
                        let (Some(b), Some(name)) = (n.binder, n.name.as_deref()) else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "bad binder",
                            ));
                        };
                        if binders.contains(&b) || names.contains(name) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "binder id repeated or name shadowed",
                            ));
                        }
                        let (Some(count), Some(base), Some(step)) = (
                            p.node(n.children[0]),
                            p.node(n.children[1]),
                            p.node(n.children[2]),
                        ) else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child",
                            ));
                        };
                        let (Some(count_ty), Some(base_ty), Some(step_ty)) =
                            (p.ty_of(count.ty), p.ty_of(base.ty), p.ty_of(step.ty))
                        else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child type",
                            ));
                        };
                        let (Some(count_ctx), Some(base_ctx), Some(step_ctx)) =
                            (p.ctx_of(count.ctx), p.ctx_of(base.ctx), p.ctx_of(step.ctx))
                        else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child ctx",
                            ));
                        };
                        if *count_ty != Type::Nat
                            || step_ty != n_ty
                            || base_ty != n_ty
                            || step_ctx != [b]
                        {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "iteration types or step context invalid",
                            ));
                        }
                        if !is_exact_split(n_ctx, count_ctx, base_ctx) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "iteration does not split its context",
                            ));
                        }
                        binders.insert(b);
                        work.push(Action::BindStep(nid));
                        work.push(Action::Enter(n.children[1]));
                        work.push(Action::Enter(n.children[0]));
                        continue;
                    }
                    TirKind::Fun => {
                        let (Some(b), Some(name)) = (n.binder, n.name.as_deref()) else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "bad binder",
                            ));
                        };
                        if binders.contains(&b) || names.contains(name) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "binder id repeated or name shadowed",
                            ));
                        }
                        let Some((arg_ty, res_ty)) = n_ty.as_fun() else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "function context or type invalid",
                            ));
                        };
                        let body = p.node(n.children[0]).ok_or_else(|| {
                            RumError::ir_violation(nid.0 as u64, n.span.clone(), "invalid child")
                        })?;
                        let body_ty = p.ty_of(body.ty);
                        let body_ctx = p.ctx_of(body.ctx);
                        let mut expected_body: SmallSet<u32> = n_ctx.iter().copied().collect();
                        expected_body.insert(b);
                        let actual_body: SmallSet<u32> = body_ctx
                            .map(|c| c.iter().copied().collect())
                            .unwrap_or_default();
                        if body_ty != Some(res_ty) || actual_body != expected_body {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "function context or type invalid",
                            ));
                        }
                        binders.insert(b);
                        names.insert(name.to_string());
                        scope.insert(b, (name.to_string(), arg_ty.clone()));
                    }
                    TirKind::If => {
                        let (Some(pred), Some(yes), Some(no)) = (
                            p.node(n.children[0]),
                            p.node(n.children[1]),
                            p.node(n.children[2]),
                        ) else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child",
                            ));
                        };
                        if p.ty_of(pred.ty) != Some(&Type::Bool)
                            || p.ty_of(yes.ty) != p.ty_of(no.ty)
                            || Some(n_ty) != p.ty_of(yes.ty)
                        {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "conditional types disagree",
                            ));
                        }
                        let (Some(pred_ctx), Some(yes_ctx), Some(no_ctx)) =
                            (p.ctx_of(pred.ctx), p.ctx_of(yes.ctx), p.ctx_of(no.ctx))
                        else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child ctx",
                            ));
                        };
                        if yes_ctx != no_ctx || !is_exact_split(n_ctx, pred_ctx, yes_ctx) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "conditional context is not an exact split",
                            ));
                        }
                    }
                    TirKind::App => {
                        let (Some(fn_n), Some(arg_n)) =
                            (p.node(n.children[0]), p.node(n.children[1]))
                        else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child",
                            ));
                        };
                        let fn_ty = p.ty_of(fn_n.ty);
                        let arg_ty = p.ty_of(arg_n.ty);
                        let ok = fn_ty
                            .and_then(|t| t.as_fun())
                            .map(|(dom, cod)| Some(dom) == arg_ty && cod == n_ty)
                            .unwrap_or(false);
                        if !ok {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "application types disagree",
                            ));
                        }
                        let (Some(fn_ctx), Some(arg_ctx)) =
                            (p.ctx_of(fn_n.ctx), p.ctx_of(arg_n.ctx))
                        else {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "invalid child ctx",
                            ));
                        };
                        if !is_exact_split(n_ctx, fn_ctx, arg_ctx) {
                            return Err(RumError::ir_violation(
                                nid.0 as u64,
                                n.span.clone(),
                                "application does not split its context",
                            ));
                        }
                    }
                    TirKind::Extern => {}
                }
                for &child in n.children.iter().rev() {
                    work.push(Action::Enter(child));
                }
            }
        }
    }
    Ok(())
}

fn is_exact_split(parent: &[u32], left: &[u32], right: &[u32]) -> bool {
    let mut li = left.iter().copied();
    let mut ri = right.iter().copied();
    let mut pi = parent.iter().copied();
    let (mut next_l, mut next_r) = (li.next(), ri.next());
    while let (Some(lv), Some(rv)) = (next_l, next_r) {
        if lv == rv {
            return false;
        }
        let expected = if lv < rv {
            next_l = li.next();
            lv
        } else {
            next_r = ri.next();
            rv
        };
        if pi.next() != Some(expected) {
            return false;
        }
    }
    for lv in next_l.into_iter().chain(li) {
        if pi.next() != Some(lv) {
            return false;
        }
    }
    for rv in next_r.into_iter().chain(ri) {
        if pi.next() != Some(rv) {
            return false;
        }
    }
    pi.next().is_none()
}
