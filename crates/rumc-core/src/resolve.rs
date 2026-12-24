use crate::ast::{Expr, ExternDecl};
use crate::diag::{RumError, Span};
use crate::smallmap::SmallMap;
use crate::types::Type;

#[derive(Debug, Clone)]
pub struct Binding {
    pub id: u32,
    pub ty: Option<Type>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ResolvedItem<'a> {
    pub expr: &'a Expr,
    pub is_extern: bool,
    pub is_step_marker: bool,
    pub binding: Option<Binding>,
}

pub fn resolve<'a>(
    root: &'a Expr,
    externs: &SmallMap<&str, &'a ExternDecl>,
) -> Result<Vec<ResolvedItem<'a>>, RumError> {
    enum Action<'a> {
        Enter(&'a Expr),
        BindStep(&'a Expr),
        Exit(&'a Expr),
    }

    let mut scope: SmallMap<&'a str, Binding> = SmallMap::new();
    let mut order: Vec<ResolvedItem<'a>> = Vec::new();
    let mut stack = vec![Action::Enter(root)];
    let mut fresh: u32 = 0;

    while let Some(action) = stack.pop() {
        match action {
            Action::Exit(expr) => {
                let name = expr.name.as_deref().unwrap_or("");
                let binding = if matches!(expr.kind.as_str(), "Fun" | "Iter") {
                    scope.remove(name)
                } else {
                    scope.get(name).cloned()
                };
                order.push(ResolvedItem {
                    expr,
                    is_extern: false,
                    is_step_marker: false,
                    binding,
                });
            }
            Action::Enter(expr) | Action::BindStep(expr) => {
                let name = expr.name.as_deref().unwrap_or("");
                let site = expr.name_span.as_ref().unwrap_or(&expr.span);
                if let Some(ext) = externs.get(name) {
                    if expr.kind == "Var" {
                        order.push(ResolvedItem {
                            expr,
                            is_extern: true,
                            is_step_marker: false,
                            binding: None,
                        });
                        continue;
                    }
                    if matches!(expr.kind.as_str(), "Fun" | "Iter") {
                        return Err(RumError::diagnostic_with_related(
                            "R0104",
                            crate::diag::diag_msg!("binder {name} collides with an extern"),
                            site.clone(),
                            "Rename the binder and its uses.",
                            vec![ext.span.clone()],
                        ));
                    }
                }
                if expr.kind == "Iter" && matches!(action, Action::Enter(_)) {
                    stack.push(Action::BindStep(expr));
                    stack.push(Action::Enter(&expr.children[1]));
                    stack.push(Action::Enter(&expr.children[0]));
                    continue;
                }
                if matches!(expr.kind.as_str(), "Fun" | "Iter") {
                    if let Some(prev) = scope.get(name) {
                        return Err(RumError::diagnostic_with_related(
                            "R0102",
                            crate::diag::diag_msg!("shadowed binder {name}"),
                            site.clone(),
                            "Rename the inner binder and its uses.",
                            vec![prev.span.clone()],
                        ));
                    }
                    if expr.kind == "Fun" && expr.param.is_none() {
                        return Err(RumError::diagnostic(
                            "R0002",
                            "missing parameter type",
                            site.clone(),
                            "Add a type annotation.",
                        ));
                    }
                    let binding = Binding {
                        id: fresh,
                        ty: expr.param.clone(),
                        span: site.clone(),
                    };
                    fresh = fresh.checked_add(1).ok_or_else(|| {
                        RumError::diagnostic(
                            "R0003",
                            "too many binders",
                            site.clone(),
                            "Reduce binder count.",
                        )
                    })?;
                    scope.insert(name, binding.clone());
                    if expr.kind == "Iter" {
                        order.push(ResolvedItem {
                            expr,
                            is_extern: false,
                            is_step_marker: true,
                            binding: Some(binding),
                        });
                        stack.push(Action::Exit(expr));
                        stack.push(Action::Enter(&expr.children[2]));
                        continue;
                    }
                } else if expr.kind == "Var" && !scope.contains_key(name) {
                    return Err(RumError::diagnostic(
                        "R0101",
                        crate::diag::diag_msg!("unbound name {name}"),
                        site.clone(),
                        "Use the name of an enclosing parameter.",
                    ));
                }
                stack.push(Action::Exit(expr));
                for child in expr.children.iter().rev() {
                    stack.push(Action::Enter(child));
                }
            }
        }
    }
    Ok(order)
}
