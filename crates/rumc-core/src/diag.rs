use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
#[cfg(not(kani))]
use std::borrow::Cow;
use std::fmt;
#[cfg(not(kani))]
use thiserror::Error;

#[cfg(not(kani))]
#[macro_export]
macro_rules! __rum_diag_msg {
    ($lit:expr $(, $($arg:tt)*)?) => {
        format!($lit $(, $($arg)*)?)
    };
}

#[cfg(kani)]
#[macro_export]
macro_rules! __rum_diag_msg {
    ($lit:expr $(, $($arg:tt)*)?) => {
        $lit
    };
}

#[allow(unused_imports)]
pub(crate) use __rum_diag_msg as diag_msg;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct Span {
    pub filename: String,
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(filename: impl Into<String>, start: usize, end: usize) -> Self {
        #[cfg(not(kani))]
        {
            Self {
                filename: filename.into(),
                start,
                end,
            }
        }
        #[cfg(kani)]
        {
            let _ = filename;
            Self {
                filename: String::new(),
                start,
                end,
            }
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}..{}", self.filename, self.start, self.end)
    }
}

#[cfg(not(kani))]
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[error("{}", self.fmt_msg())]
pub struct RumError(Box<RumErrorInner>);

#[cfg(not(kani))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct RumErrorInner {
    pub code: Cow<'static, str>,
    pub message: Cow<'static, str>,
    pub span: Option<Span>,
    pub hint: Cow<'static, str>,
    pub related: Option<Vec<Span>>,
    pub is_ir_violation: bool,
    pub violation_node_id: Option<u64>,
}

#[cfg(not(kani))]
impl RumError {
    pub fn code(&self) -> &str {
        self.0.code.as_ref()
    }

    pub fn message(&self) -> &str {
        self.0.message.as_ref()
    }

    pub fn span(&self) -> Option<&Span> {
        self.0.span.as_ref()
    }

    pub fn hint(&self) -> &str {
        self.0.hint.as_ref()
    }

    pub fn related(&self) -> &[Span] {
        self.0.related.as_deref().unwrap_or(&[])
    }

    pub fn is_ir_violation(&self) -> bool {
        self.0.is_ir_violation
    }

    pub fn violation_node_id(&self) -> Option<u64> {
        self.0.violation_node_id
    }

    pub fn diagnostic(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<Cow<'static, str>>,
        span: Span,
        hint: impl Into<Cow<'static, str>>,
    ) -> Self {
        Self(Box::new(RumErrorInner {
            code: code.into(),
            message: message.into(),
            span: Some(span),
            hint: hint.into(),
            related: None,
            is_ir_violation: false,
            violation_node_id: None,
        }))
    }

    pub fn diagnostic_with_related(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<Cow<'static, str>>,
        span: Span,
        hint: impl Into<Cow<'static, str>>,
        related: Vec<Span>,
    ) -> Self {
        Self(Box::new(RumErrorInner {
            code: code.into(),
            message: message.into(),
            span: Some(span),
            hint: hint.into(),
            related: if related.is_empty() {
                None
            } else {
                Some(related)
            },
            is_ir_violation: false,
            violation_node_id: None,
        }))
    }

    pub fn layout(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<Cow<'static, str>>,
        hint: impl Into<Cow<'static, str>>,
    ) -> Self {
        Self(Box::new(RumErrorInner {
            code: code.into(),
            message: message.into(),
            span: None,
            hint: hint.into(),
            related: None,
            is_ir_violation: false,
            violation_node_id: None,
        }))
    }

    pub fn layout_with_span(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<Cow<'static, str>>,
        span: Span,
        hint: impl Into<Cow<'static, str>>,
    ) -> Self {
        Self(Box::new(RumErrorInner {
            code: code.into(),
            message: message.into(),
            span: Some(span),
            hint: hint.into(),
            related: None,
            is_ir_violation: false,
            violation_node_id: None,
        }))
    }

    pub fn ir_violation(node_id: u64, span: Span, message: impl Into<String>) -> Self {
        let msg = message.into();
        Self(Box::new(RumErrorInner {
            code: Cow::Borrowed("IE0001"),
            message: Cow::Owned(format!("node {node_id}: {msg}")),
            span: Some(span),
            hint: Cow::Borrowed("Check compiler annotations and binder resolution."),
            related: None,
            is_ir_violation: true,
            violation_node_id: Some(node_id),
        }))
    }

    pub fn lir_violation(message: impl Into<Cow<'static, str>>) -> Self {
        Self(Box::new(RumErrorInner {
            code: Cow::Borrowed("IE0001"),
            message: message.into(),
            span: None,
            hint: Cow::Borrowed("Check the emitted tensor layout."),
            related: None,
            is_ir_violation: false,
            violation_node_id: None,
        }))
    }

    fn fmt_msg(&self) -> String {
        let mut s = self.0.code.to_string();
        if let Some(span) = &self.0.span {
            s.push_str(&format!(" at {span}"));
        }
        s.push_str(&format!(": {}", self.0.message));
        for item in self.related() {
            s.push_str(&format!("\n  related: {item}"));
        }
        if !self.0.hint.is_empty() {
            s.push_str(&format!("\n  hint: {}", self.0.hint));
        }
        s
    }
}

#[cfg(kani)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RumError {
    code: &'static str,
    message: &'static str,
    hint: &'static str,
    is_ir_violation: bool,
    violation_node_id: Option<u64>,
}

#[cfg(kani)]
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
