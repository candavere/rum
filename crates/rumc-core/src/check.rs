use crate::ast::{ExternDecl, HoleSpec, Program};
use crate::diag::{RumError, Span};
use crate::parse::parse;
use crate::resolve::resolve;
use crate::smallmap::{SmallMap, SmallSet};
use crate::tir::{NodeId, TirKind, TirNode, TypedProgram};
use crate::types::{CtxArena, Type, TypeArena};
use crate::verify::verify_tir;

fn mismatch(expected: &Type, found: &Type, span: &Span, other: &Span) -> RumError {
    RumError::diagnostic_with_related(
        "R0203",
        crate::diag::diag_msg!("expected {expected}, found {found}"),
        span.clone(),
        "Match the expression to the declared type.",
        vec![other.clone()],
    )
}

fn first_overlap<'a>(
    a: &SmallMap<u32, Span>,
    b: &'a SmallMap<u32, Span>,
) -> Option<(u32, &'a Span)> {
    let mut best: Option<(u32, &'a Span)> = None;
    for (&k, span) in b {
        if a.contains_key(&k) {
            match best {
                None => best = Some((k, span)),
                Some((_, best_span)) if span.start < best_span.start => best = Some((k, span)),
                _ => {}
            }
        }
    }
    best
}

fn get_node(nodes: &[TirNode], id: NodeId, fallback_span: &Span) -> Result<TirNode, RumError> {
    nodes.get(id.0 as usize).cloned().ok_or_else(|| {
        RumError::ir_violation(id.0 as u64, fallback_span.clone(), "invalid node id")
    })
}

pub fn check_source(source: &str, filename: &str) -> Result<TypedProgram, RumError> {
    let p = parse(source, filename)?;
    check(&p)
}

pub fn check(p: &Program) -> Result<TypedProgram, RumError> {
    let mut types = TypeArena::new();
    let mut contexts = CtxArena::new();
    let mut nodes: Vec<TirNode> = Vec::new();
    let mut built: Vec<(NodeId, SmallMap<u32, Span>)> = Vec::new();
    let mut names: SmallMap<u32, String> = SmallMap::new();
    let mut step_types: SmallMap<u32, Type> = SmallMap::new();
    let mut externs: SmallMap<&str, &ExternDecl> = SmallMap::new();
    let mut holes: Vec<HoleSpec> = Vec::new();

    for decl in &p.externs {
        if let Some(prev) = externs.get(decl.name.as_str()) {
            return Err(RumError::diagnostic_with_related(
                "R0103",
                crate::diag::diag_msg!("duplicate extern {}", decl.name),
                decl.span.clone(),
                "Declare the external module only once.",
                vec![prev.span.clone()],
            ));
        }
        let Some((in_ty, out_ty)) = decl.ty.as_fun() else {
            return Err(RumError::diagnostic(
                "R0203",
                crate::diag::diag_msg!(
                    "expected a function for extern {}, found {}",
                    decl.name,
                    decl.ty
                ),
                decl.span.clone(),
                "Declare the input and output types as an arrow.",
            ));
        };
        externs.insert(decl.name.as_str(), decl);
        holes.push(HoleSpec {
            name: decl.name.clone(),
            in_type: in_ty.clone(),
            out_type: out_ty.clone(),
        });
    }

    let order = resolve(&p.root, &externs)?;
    for item in order {
        let expr = item.expr;
        let binding = item.binding;
        if item.is_step_marker {
            if let Some(b) = binding {
                let (Some((count_id, _)), Some((base_id, _))) = (
                    built.len().checked_sub(2).and_then(|i| built.get(i)),
                    built.last(),
                ) else {
                    return Err(RumError::diagnostic(
                        "R0001",
                        "incomplete iteration expression",
                        expr.span.clone(),
                        "Supply count and base expressions.",
                    ));
                };
                let count_node = get_node(&nodes, *count_id, &expr.span)?;
                let base_node = get_node(&nodes, *base_id, &expr.span)?;
                let count_ty = types.get(count_node.ty).cloned();
                if count_ty.as_ref() != Some(&Type::Nat) {
                    let count_ty_str = count_ty.map(|t| t.to_string()).unwrap_or_default();
                    return Err(RumError::diagnostic(
                        "R0207",
                        crate::diag::diag_msg!("expected Nat count, found {count_ty_str}"),
                        count_node.span,
                        "Use a Nat as the iteration count.",
                    ));
                }
                if let Some(base_ty) = types.get(base_node.ty) {
                    step_types.insert(b.id, base_ty.clone());
                }
            }
            continue;
        }

        let mut uses: SmallMap<u32, Span> = SmallMap::new();
        let mut children: Vec<NodeId> = Vec::new();
        let (kind, ty): (TirKind, Type) = if item.is_extern {
            let ext_name = expr.name.as_deref().unwrap_or("");
            let ext_ty = externs.get(ext_name).map(|d| d.ty.clone()).ok_or_else(|| {
                RumError::diagnostic(
                    "R0101",
                    crate::diag::diag_msg!("unbound name {ext_name}"),
                    expr.span.clone(),
                    "Declare the extern.",
                )
            })?;
            (TirKind::Extern, ext_ty)
        } else {
            match expr.kind.as_str() {
                "True" => (TirKind::True, Type::Bool),
                "False" => (TirKind::False, Type::Bool),
                "Zero" => (TirKind::Zero, Type::Nat),
                "Numeral" => (TirKind::Numeral, Type::Nat),
                "Succ" => {
                    let (operand_id, op_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing operand",
                            expr.span.clone(),
                            "Supply a Nat.",
                        )
                    })?;
                    let op_node = get_node(&nodes, operand_id, &expr.span)?;
                    let op_ty = types.get(op_node.ty).cloned().unwrap_or(Type::Bool);
                    if op_ty != Type::Nat {
                        return Err(mismatch(&Type::Nat, &op_ty, &op_node.span, &expr.span));
                    }
                    uses = op_uses;
                    children.push(operand_id);
                    (TirKind::Succ, Type::Nat)
                }
                "Iter" => {
                    let b = binding.as_ref().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing iter binder",
                            expr.span.clone(),
                            "Supply a binder.",
                        )
                    })?;
                    let (step_id, body_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing iter step",
                            expr.span.clone(),
                            "Supply a step.",
                        )
                    })?;
                    let (base_id, base_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing iter base",
                            expr.span.clone(),
                            "Supply a base.",
                        )
                    })?;
                    let (count_id, count_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing iter count",
                            expr.span.clone(),
                            "Supply a count.",
                        )
                    })?;

                    let mut first_capture: Option<(u32, &Span)> = None;
                    for (&k, sp) in &body_uses {
                        if k != b.id {
                            match first_capture {
                                None => first_capture = Some((k, sp)),
                                Some((_, best)) if sp.start < best.start => {
                                    first_capture = Some((k, sp))
                                }
                                _ => {}
                            }
                        }
                    }
                    if let Some((key, sp)) = first_capture {
                        let vname = names.get(&key).map(|s| s.as_str()).unwrap_or("");
                        return Err(RumError::diagnostic_with_related(
                            "R0208",
                            crate::diag::diag_msg!("iter step captures outer linear variable {vname}"),
                            sp.clone(),
                            "Use only the iteration variable in the step. Pass other data through the base.",
                            vec![b.span.clone()],
                        ));
                    }
                    if !body_uses.contains_key(&b.id) {
                        let vname = expr.name.as_deref().unwrap_or("");
                        return Err(RumError::diagnostic(
                            "R0202",
                            crate::diag::diag_msg!("unused variable {vname}"),
                            b.span.clone(),
                            crate::diag::diag_msg!("Use {vname} exactly once in the step."),
                        ));
                    }
                    let base_node = get_node(&nodes, base_id, &expr.span)?;
                    let step_node = get_node(&nodes, step_id, &expr.span)?;
                    let base_ty = types.get(base_node.ty).cloned().unwrap_or(Type::Bool);
                    let step_ty = types.get(step_node.ty).cloned().unwrap_or(Type::Bool);
                    if step_ty != base_ty {
                        return Err(RumError::diagnostic_with_related(
                            "R0209",
                            crate::diag::diag_msg!(
                                "iter step must return {base_ty}, found {step_ty}"
                            ),
                            step_node.span,
                            "Return a value of the base type at each step.",
                            vec![base_node.span],
                        ));
                    }
                    uses = count_uses;
                    if let Some((key, sp)) = first_overlap(&uses, &base_uses) {
                        let vname = names.get(&key).map(|s| s.as_str()).unwrap_or("");
                        let prev = uses.get(&key).cloned().unwrap_or_else(|| sp.clone());
                        return Err(RumError::diagnostic_with_related(
                            "R0201",
                            crate::diag::diag_msg!("variable {vname} used twice"),
                            sp.clone(),
                            "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                            vec![prev],
                        ));
                    }
                    uses.extend(base_uses);
                    children = vec![count_id, base_id, step_id];
                    (TirKind::Iter, base_ty)
                }
                "Var" => {
                    let b = binding.as_ref().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0101",
                            "unbound variable",
                            expr.span.clone(),
                            "Bind the variable.",
                        )
                    })?;
                    let vty = match &b.ty {
                        Some(t) => t.clone(),
                        None => step_types.get(&b.id).cloned().ok_or_else(|| {
                            RumError::diagnostic(
                                "R0101",
                                "missing step type",
                                expr.span.clone(),
                                "Check iter base.",
                            )
                        })?,
                    };
                    let vname = expr.name.clone().unwrap_or_default();
                    names.insert(b.id, vname);
                    uses.insert(
                        b.id,
                        expr.name_span.clone().unwrap_or_else(|| expr.span.clone()),
                    );
                    (TirKind::Var, vty)
                }
                "Fun" => {
                    let b = binding.as_ref().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing fun binder",
                            expr.span.clone(),
                            "Supply a binder.",
                        )
                    })?;
                    let (body_id, mut body_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing fun body",
                            expr.span.clone(),
                            "Supply a body.",
                        )
                    })?;
                    if !body_uses.contains_key(&b.id) {
                        let vname = expr.name.as_deref().unwrap_or("");
                        return Err(RumError::diagnostic(
                            "R0202",
                            crate::diag::diag_msg!("unused variable {vname}"),
                            b.span.clone(),
                            crate::diag::diag_msg!(
                                "Use {vname} exactly once in the body, or remove the binder."
                            ),
                        ));
                    }
                    body_uses.remove(&b.id);
                    let arg_ty = b.ty.clone().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0002",
                            "missing parameter type",
                            b.span.clone(),
                            "Add a type annotation.",
                        )
                    })?;
                    let body_node = get_node(&nodes, body_id, &expr.span)?;
                    let res_ty = types.get(body_node.ty).cloned().unwrap_or(Type::Bool);
                    uses = body_uses;
                    children.push(body_id);
                    (TirKind::Fun, Type::fun(arg_ty, res_ty))
                }
                "App" => {
                    let (arg_id, arg_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing argument",
                            expr.span.clone(),
                            "Supply an argument.",
                        )
                    })?;
                    let (fn_id, mut fn_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing function",
                            expr.span.clone(),
                            "Supply a function.",
                        )
                    })?;
                    if let Some((key, sp)) = first_overlap(&fn_uses, &arg_uses) {
                        let prev = fn_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());
                        return Err(RumError::diagnostic_with_related(
                            "R0201",
                            "variable used twice",
                            sp.clone(),
                            "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                            vec![prev],
                        ));
                    }
                    let fn_node = get_node(&nodes, fn_id, &expr.span)?;
                    let arg_node = get_node(&nodes, arg_id, &expr.span)?;
                    let fn_ty = types.get(fn_node.ty).cloned().unwrap_or(Type::Bool);
                    let arg_ty = types.get(arg_node.ty).cloned().unwrap_or(Type::Bool);
                    let Some((dom, cod)) = fn_ty.as_fun() else {
                        return Err(RumError::diagnostic(
                            "R0204",
                            crate::diag::diag_msg!("cannot apply {fn_ty}"),
                            fn_node.span,
                            "Put a function to the left of the argument.",
                        ));
                    };
                    if dom != &arg_ty {
                        return Err(mismatch(dom, &arg_ty, &arg_node.span, &fn_node.span));
                    }
                    let res = cod.clone();
                    fn_uses.extend(arg_uses);
                    uses = fn_uses;
                    children = vec![fn_id, arg_id];
                    (TirKind::App, res)
                }
                "If" => {
                    let (no_id, right_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing else branch",
                            expr.span.clone(),
                            "Supply else branch.",
                        )
                    })?;
                    let (yes_id, left_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing then branch",
                            expr.span.clone(),
                            "Supply then branch.",
                        )
                    })?;
                    let (pred_id, mut pred_uses) = built.pop().ok_or_else(|| {
                        RumError::diagnostic(
                            "R0001",
                            "missing condition",
                            expr.span.clone(),
                            "Supply a condition.",
                        )
                    })?;
                    let pred_node = get_node(&nodes, pred_id, &expr.span)?;
                    let pred_ty = types.get(pred_node.ty).cloned().unwrap_or(Type::Bool);
                    if pred_ty != Type::Bool {
                        return Err(RumError::diagnostic(
                            "R0206",
                            crate::diag::diag_msg!("expected Bool condition, found {pred_ty}"),
                            pred_node.span,
                            "Use a Bool selector.",
                        ));
                    }
                    for branch_uses in [&left_uses, &right_uses] {
                        if let Some((key, sp)) = first_overlap(&pred_uses, branch_uses) {
                            let vname = names.get(&key).map(|s| s.as_str()).unwrap_or("");
                            let prev = pred_uses.get(&key).cloned().unwrap_or_else(|| sp.clone());
                            return Err(RumError::diagnostic_with_related(
                                "R0201",
                                crate::diag::diag_msg!("variable {vname} used twice"),
                                sp.clone(),
                                "rum is linear: each variable is used once. Use it in one place, or in both branches of an if.",
                                vec![prev],
                            ));
                        }
                    }
                    let yes_node = get_node(&nodes, yes_id, &expr.span)?;
                    let no_node = get_node(&nodes, no_id, &expr.span)?;
                    let yes_ty = types.get(yes_node.ty).cloned().unwrap_or(Type::Bool);
                    let no_ty = types.get(no_node.ty).cloned().unwrap_or(Type::Bool);
                    if yes_ty != no_ty {
                        return Err(mismatch(&yes_ty, &no_ty, &no_node.span, &yes_node.span));
                    }
                    let mut diff = SmallSet::new();
                    for &k in left_uses.keys() {
                        if !right_uses.contains_key(&k) {
                            diff.insert(k);
                        }
                    }
                    for &k in right_uses.keys() {
                        if !left_uses.contains_key(&k) {
                            diff.insert(k);
                        }
                    }
                    if !diff.is_empty() {
                        let variables = diff
                            .iter()
                            .map(|k| names.get(k).map(|s| s.as_str()).unwrap_or(""))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return Err(RumError::diagnostic_with_related(
                            "R0205",
                            crate::diag::diag_msg!(
                                "if branches use different variables: {variables}"
                            ),
                            no_node.span,
                            "Use the same linear inputs in the two branches.",
                            vec![yes_node.span],
                        ));
                    }
                    pred_uses.extend(left_uses);
                    uses = pred_uses;
                    children = vec![pred_id, yes_id, no_id];
                    (TirKind::If, yes_ty)
                }
                other => {
                    return Err(RumError::diagnostic(
                        "R0001",
                        crate::diag::diag_msg!("unexpected term {other}"),
                        expr.span.clone(),
                        "Use a Boolean literal, variable, function or application.",
                    ));
                }
            }
        };

        let ctx_vec: Vec<u32> = uses.keys().copied().collect();
        let ty_id = types.intern(ty);
        let ctx_id = contexts.intern(ctx_vec);
        let node_id = NodeId(nodes.len() as u32);
        let node_name = expr.name.clone();
        nodes.push(TirNode {
            id: node_id,
            kind,
            ty: ty_id,
            ctx: ctx_id,
            span: expr.span.clone(),
            binder: if item.is_extern {
                None
            } else {
                binding.as_ref().map(|b| b.id)
            },
            name: node_name,
            children,
        });
        built.push((node_id, uses));
    }

    let (root_id, _) = built.pop().ok_or_else(|| {
        RumError::diagnostic("R0002", "empty program", p.span.clone(), "Add a term body.")
    })?;
    let root_node = get_node(&nodes, root_id, &p.span)?;
    let root_ty = types.get(root_node.ty).cloned().unwrap_or(Type::Bool);
    if root_ty != p.ty {
        return Err(mismatch(&p.ty, &root_ty, &root_node.span, &p.type_span));
    }
    let root_ty_id = types.intern(root_ty);
    let result = TypedProgram {
        name: p.name.clone(),
        ty: root_ty_id,
        root: root_id,
        source: p.source.clone(),
        filename: p.filename.clone(),
        types,
        contexts,
        nodes,
        shared: std::collections::BTreeSet::new(),
        externs: holes,
    };
    verify_tir(&result)?;
    Ok(result)
}
