use crate::diag::Span;
use crate::lir::{verify_lir_unsealed, Layout};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RumError {
    code: &'static str,
    message: &'static str,
    hint: &'static str,
    is_ir_violation: bool,
    violation_node_id: Option<u64>,
}

impl RumError {
    pub fn code(&self) -> &str {
        self.code
    }

    pub fn message(&self) -> &str {
        self.message
    }

    pub fn span(&self) -> Option<&Span> {
        None
    }

    pub fn hint(&self) -> &str {
        self.hint
    }

    pub fn related(&self) -> &[Span] {
        &[]
    }

    pub fn is_ir_violation(&self) -> bool {
        self.is_ir_violation
    }

    pub fn violation_node_id(&self) -> Option<u64> {
        self.violation_node_id
    }

    pub fn diagnostic(
        code: &'static str,
        message: &'static str,
        _span: Span,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            message,
            hint,
            is_ir_violation: false,
            violation_node_id: None,
        }
    }

    pub fn diagnostic_with_related(
        code: &'static str,
        message: &'static str,
        _span: Span,
        hint: &'static str,
        _related: Vec<Span>,
    ) -> Self {
        Self {
            code,
            message,
            hint,
            is_ir_violation: false,
            violation_node_id: None,
        }
    }

    pub fn layout(code: &'static str, message: &'static str, hint: &'static str) -> Self {
        Self {
            code,
            message,
            hint,
            is_ir_violation: false,
            violation_node_id: None,
        }
    }

    pub fn layout_with_span(
        code: &'static str,
        message: &'static str,
        _span: Span,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            message,
            hint,
            is_ir_violation: false,
            violation_node_id: None,
        }
    }

    pub fn ir_violation(node_id: u64, _span: Span, message: &'static str) -> Self {
        Self {
            code: "IE0001",
            message,
            hint: "Check compiler annotations and binder resolution.",
            is_ir_violation: true,
            violation_node_id: Some(node_id),
        }
    }

    pub fn lir_violation(message: &'static str) -> Self {
        Self {
            code: "IE0001",
            message,
            hint: "Check the emitted tensor layout.",
            is_ir_violation: false,
            violation_node_id: None,
        }
    }
}

pub(crate) fn overflow_dim_err(_ty_desc: &str, _acc: u64, _factor: u64) -> RumError {
    RumError::layout(
        "R0401",
        "dimension exceeds u64",
        "Factor the type into smaller components.",
    )
}

pub(crate) fn overflow_shape_err(_shape: &[i64], _acc: u64, _factor: u64) -> RumError {
    RumError::layout(
        "R0401",
        "shape product exceeds u64",
        "Factor the type into smaller components.",
    )
}

pub(crate) fn lir_check(ok: bool, msg: &'static str) -> Result<(), RumError> {
    if ok {
        Ok(())
    } else {
        Err(RumError::lir_violation(msg))
    }
}

pub(crate) fn seal_and_verify(res: Layout) -> Result<Layout, RumError> {
    verify_lir_unsealed(&res)?;
    Ok(res)
}

pub(crate) fn seal_and_verify_lower(raw: Layout) -> Result<Layout, RumError> {
    verify_lir_unsealed(&raw)?;
    Ok(raw)
}
