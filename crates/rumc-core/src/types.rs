use crate::diag::RumError;
use crate::smallmap::SmallMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::hash::{Hash, Hasher};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub struct TypeId(pub u32);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub struct CtxId(pub u32);

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub enum Type {
    Bool,
    Nat,
    Vec(u32),
    Fun(Box<Type>, Box<Type>),
}

impl Clone for Type {
    fn clone(&self) -> Self {
        enum Frame<'a> {
            Enter(&'a Type),
            BuildFun,
        }
        let mut stack = Vec::with_capacity(4);
        stack.push(Frame::Enter(self));
        let mut out: Vec<Type> = Vec::with_capacity(4);
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(Type::Bool) => out.push(Type::Bool),
                Frame::Enter(Type::Nat) => out.push(Type::Nat),
                Frame::Enter(Type::Vec(n)) => out.push(Type::Vec(*n)),
                Frame::Enter(Type::Fun(a, r)) => {
                    stack.push(Frame::BuildFun);
                    stack.push(Frame::Enter(r.as_ref()));
                    stack.push(Frame::Enter(a.as_ref()));
                }
                Frame::BuildFun => {
                    let (Some(r), Some(a)) = (out.pop(), out.pop()) else {
                        return Type::Bool;
                    };
                    out.push(Type::fun(a, r));
                }
            }
        }
        out.pop().unwrap_or(Type::Bool)
    }
}

impl Type {
    pub fn bool_ty() -> Self {
        Type::Bool
    }

    pub fn nat_ty() -> Self {
        Type::Nat
    }

    pub fn vec_ty(size: u32) -> Self {
        Type::Vec(size)
    }

    pub fn fun(arg: Type, result: Type) -> Self {
        Type::Fun(Box::new(arg), Box::new(result))
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Type::Bool => "Bool",
            Type::Nat => "Nat",
            Type::Vec(_) => "Vec",
            Type::Fun(_, _) => "Fun",
        }
    }

    pub fn as_fun(&self) -> Option<(&Type, &Type)> {
        match self {
            Type::Fun(a, r) => Some((a.as_ref(), r.as_ref())),
            _ => None,
        }
    }

    pub fn is_fun(&self) -> bool {
        matches!(self, Type::Fun(_, _))
    }

    pub fn is_nat(&self) -> bool {
        matches!(self, Type::Nat)
    }

    pub fn is_bool(&self) -> bool {
        matches!(self, Type::Bool)
    }

    pub fn width(&self) -> usize {
        let mut work = vec![self];
        let mut total = 0usize;
        while let Some(ty) = work.pop() {
            match ty {
                Type::Fun(a, r) => {
                    work.push(a);
                    work.push(r);
                }
                _ => total = total.saturating_add(1),
            }
        }
        total
    }

    pub fn dim(&self) -> Result<u64, RumError> {
        let leaf = |ty: &Type| -> Option<Result<u64, RumError>> {
            match ty {
                Type::Bool => Some(Ok(2)),
                Type::Vec(n) => Some(Ok(*n as u64)),
                Type::Nat => Some(Err(RumError::layout(
                    "R0403",
                    "Nat has no finite materialized dimension",
                    "Apply the function inside the program and keep Nat axes symbolic.",
                ))),
                Type::Fun(_, _) => None,
            }
        };
        if let Some(res) = leaf(self) {
            return res;
        }
        if let Type::Fun(a, r) = self {
            if let (Some(ra), Some(rr)) = (leaf(a), leaf(r)) {
                return mul_dim_for(self, ra?, rr?);
            }
        }
        let mut total: u64 = 1;
        let mut work = vec![self];
        while let Some(ty) = work.pop() {
            match ty {
                Type::Fun(a, r) => {
                    work.push(a);
                    work.push(r);
                }
                Type::Nat => {
                    return Err(RumError::layout(
                        "R0403",
                        "Nat has no finite materialized dimension",
                        "Apply the function inside the program and keep Nat axes symbolic.",
                    ));
                }
                Type::Bool => {
                    total = mul_dim_for(self, total, 2)?;
                }
                Type::Vec(size) => {
                    total = mul_dim_for(self, total, *size as u64)?;
                }
            }
        }
        Ok(total)
    }

    pub fn dim_u128_checked(&self) -> Result<u64, RumError> {
        self.dim()
    }

    pub fn shape(&self) -> Result<Vec<i64>, RumError> {
        match self {
            Type::Nat => Ok(vec![-1]),
            Type::Fun(a, r) => {
                let _ = self.dim()?;
                let rd = r.dim()?;
                let ad = a.dim()?;
                Ok(vec![
                    i64::try_from(rd).map_err(|_| {
                        RumError::layout(
                            "R0401",
                            crate::diag::diag_msg!(
                                "dimension overflow for type {self}: product {rd} exceeds i64"
                            ),
                            "Factor the type into smaller components.",
                        )
                    })?,
                    i64::try_from(ad).map_err(|_| {
                        RumError::layout(
                            "R0401",
                            crate::diag::diag_msg!(
                                "dimension overflow for type {self}: product {ad} exceeds i64"
                            ),
                            "Factor the type into smaller components.",
                        )
                    })?,
                ])
            }
            _ => {
                let d = self.dim()?;
                Ok(vec![d as i64])
            }
        }
    }

    pub fn too_large(&self, limit: u64) -> bool {
        let mut pending = vec![self];
        let mut size: u128 = 1;
        let lim = limit as u128;
        let cap = lim.saturating_add(1);
        while let Some(current) = pending.pop() {
            match current {
                Type::Nat => return true,
                Type::Fun(a, r) => {
                    pending.push(a);
                    pending.push(r);
                }
                Type::Bool => {
                    size = cap.min(size.saturating_mul(2));
                }
                Type::Vec(n) => {
                    size = cap.min(size.saturating_mul(*n as u128));
                }
            }
        }
        size > lim
    }
}

impl PartialEq for Type {
    fn eq(&self, other: &Self) -> bool {
        let mut work = vec![(self, other)];
        while let Some((left, right)) = work.pop() {
            match (left, right) {
                (Type::Bool, Type::Bool) | (Type::Nat, Type::Nat) => {}
                (Type::Vec(a), Type::Vec(b)) if a == b => {}
                (Type::Fun(la, lr), Type::Fun(ra, rr)) => {
                    work.push((la.as_ref(), ra.as_ref()));
                    work.push((lr.as_ref(), rr.as_ref()));
                }
                _ => return false,
            }
        }
        true
    }
}

impl Eq for Type {}

impl PartialOrd for Type {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Type {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let mut work = vec![(self, other)];
        while let Some((left, right)) = work.pop() {
            let tag = |t: &Type| -> u8 {
                match t {
                    Type::Bool => 0,
                    Type::Nat => 1,
                    Type::Vec(_) => 2,
                    Type::Fun(_, _) => 3,
                }
            };
            match tag(left).cmp(&tag(right)) {
                std::cmp::Ordering::Equal => match (left, right) {
                    (Type::Vec(a), Type::Vec(b)) => match a.cmp(b) {
                        std::cmp::Ordering::Equal => {}
                        ord => return ord,
                    },
                    (Type::Fun(la, lr), Type::Fun(ra, rr)) => {
                        work.push((lr.as_ref(), rr.as_ref()));
                        work.push((la.as_ref(), ra.as_ref()));
                    }
                    _ => {}
                },
                ord => return ord,
            }
        }
        std::cmp::Ordering::Equal
    }
}

impl Hash for Type {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut work = vec![self];
        while let Some(cur) = work.pop() {
            match cur {
                Type::Bool => 0u8.hash(state),
                Type::Nat => 1u8.hash(state),
                Type::Vec(n) => {
                    2u8.hash(state);
                    n.hash(state);
                }
                Type::Fun(a, r) => {
                    3u8.hash(state);
                    work.push(r.as_ref());
                    work.push(a.as_ref());
                }
            }
        }
    }
}

impl Drop for Type {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        if let Type::Fun(a, r) = self {
            let dummy_a = Box::new(Type::Bool);
            let dummy_r = Box::new(Type::Bool);
            stack.push(std::mem::replace(a, dummy_a));
            stack.push(std::mem::replace(r, dummy_r));
        }
        while let Some(mut boxed) = stack.pop() {
            if let Type::Fun(a, r) = &mut *boxed {
                let dummy_a = Box::new(Type::Bool);
                let dummy_r = Box::new(Type::Bool);
                stack.push(std::mem::replace(a, dummy_a));
                stack.push(std::mem::replace(r, dummy_r));
            }
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Item<'a> {
            Ty(&'a Type),
            Text(&'a str),
        }
        let mut work = vec![Item::Ty(self)];
        while let Some(item) = work.pop() {
            match item {
                Item::Text(s) => f.write_str(s)?,
                Item::Ty(Type::Bool) => f.write_str("Bool")?,
                Item::Ty(Type::Nat) => f.write_str("Nat")?,
                Item::Ty(Type::Vec(n)) => write!(f, "Vec[{n}]")?,
                Item::Ty(Type::Fun(a, r)) => {
                    work.push(Item::Ty(r.as_ref()));
                    work.push(Item::Text(" -> "));
                    if a.is_fun() {
                        work.push(Item::Text(")"));
                        work.push(Item::Ty(a.as_ref()));
                        work.push(Item::Text("("));
                    } else {
                        work.push(Item::Ty(a.as_ref()));
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct TypeArena {
    types: Vec<Type>,
    #[serde(skip)]
    #[schemars(skip)]
    index: SmallMap<Type, TypeId>,
}

impl TypeArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, ty: Type) -> TypeId {
        if let Some(&id) = self.index.get(&ty) {
            return id;
        }
        let id = TypeId(self.types.len() as u32);
        self.index.insert(ty.clone(), id);
        self.types.push(ty);
        id
    }

    pub fn get(&self, id: TypeId) -> Option<&Type> {
        self.types.get(id.0 as usize)
    }

    pub fn types(&self) -> &[Type] {
        &self.types
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CtxArena {
    ctxs: Vec<Vec<u32>>,
    #[serde(skip)]
    #[schemars(skip)]
    index: SmallMap<Vec<u32>, CtxId>,
}

impl CtxArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, mut ctx: Vec<u32>) -> CtxId {
        ctx.sort_unstable();
        ctx.dedup();
        if let Some(&id) = self.index.get(&ctx) {
            return id;
        }
        let id = CtxId(self.ctxs.len() as u32);
        self.index.insert(ctx.clone(), id);
        self.ctxs.push(ctx);
        id
    }

    pub fn intern_sorted(&mut self, ctx: Vec<u32>) -> CtxId {
        if let Some(&id) = self.index.get(&ctx) {
            return id;
        }
        let id = CtxId(self.ctxs.len() as u32);
        self.index.insert(ctx.clone(), id);
        self.ctxs.push(ctx);
        id
    }

    pub fn get(&self, id: CtxId) -> Option<&[u32]> {
        self.ctxs.get(id.0 as usize).map(|v| v.as_slice())
    }

    pub fn ctxs(&self) -> &[Vec<u32>] {
        &self.ctxs
    }
}

/// Leaf atom of a symbolic dimension expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimAtom {
    Fixed(u64),
    SlotLen(usize),
}

/// Symbolic dimension expression for materialized and Nat-indexed types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimExpr {
    Fixed(u64),
    SlotLen(usize),
    Sum(DimAtom, DimAtom),
    Max(DimAtom, DimAtom),
    Mul(DimAtom, DimAtom),
}

/// Convert a type into a symbolic dimension expression.
/// Functions containing `Nat` are rejected with `R0403` because they cannot be materialized.
pub fn dim_expr(ty: &Type, nat_slot: Option<usize>) -> Result<DimExpr, RumError> {
    match ty {
        Type::Bool => Ok(DimExpr::Fixed(2)),
        Type::Vec(n) => Ok(DimExpr::Fixed(*n as u64)),
        Type::Nat => nat_slot.map(DimExpr::SlotLen).ok_or_else(|| {
            RumError::layout(
                "R0403",
                "Nat has no finite materialized dimension",
                "Apply the function inside the program and keep Nat axes symbolic.",
            )
        }),
        Type::Fun(a, r) => {
            let da = a.dim()?;
            let dr = r.dim()?;
            Ok(DimExpr::Mul(DimAtom::Fixed(da), DimAtom::Fixed(dr)))
        }
    }
}

#[cfg(not(kani))]
fn overflow_dim_err(ty_desc: &str, acc: u64, factor: u64) -> RumError {
    let product = (acc as u128) * (factor as u128);
    RumError::layout(
        "R0401",
        format!("dimension overflow for type {ty_desc}: product {product} exceeds u64"),
        "Factor the type into smaller components.",
    )
}

#[cfg(kani)]
use crate::kani_support::overflow_dim_err;

fn mul_dim_for(ty: &Type, acc: u64, factor: u64) -> Result<u64, RumError> {
    match acc.checked_mul(factor) {
        Some(v) => Ok(v),
        None => {
            #[cfg(not(kani))]
            {
                Err(overflow_dim_err(&format!("{ty}"), acc, factor))
            }
            #[cfg(kani)]
            {
                let _ = ty;
                Err(overflow_dim_err("", acc, factor))
            }
        }
    }
}

fn mul_dim(acc: u64, factor: u64) -> Result<u64, RumError> {
    acc.checked_mul(factor)
        .ok_or_else(|| overflow_dim_err("dimension", acc, factor))
}

fn eval_atom(atom: DimAtom, lens: &[u64]) -> Result<u64, RumError> {
    match atom {
        DimAtom::Fixed(v) => Ok(v),
        DimAtom::SlotLen(idx) => lens.get(idx).copied().ok_or_else(|| {
            RumError::layout("R0404", "missing Nat slot length", "Supply slot lengths.")
        }),
    }
}

/// Evaluate a symbolic dimension expression under concrete Nat slot lengths with checked arithmetic.
pub fn eval_dim(expr: &DimExpr, lens: &[u64]) -> Result<u64, RumError> {
    match *expr {
        DimExpr::Fixed(v) => Ok(v),
        DimExpr::SlotLen(idx) => eval_atom(DimAtom::SlotLen(idx), lens),
        DimExpr::Sum(a, b) => eval_atom(a, lens)?
            .checked_add(eval_atom(b, lens)?)
            .ok_or_else(|| {
                RumError::layout("R0401", "dimension sum exceeds u64", "Factor the type.")
            }),
        DimExpr::Max(a, b) => Ok(eval_atom(a, lens)?.max(eval_atom(b, lens)?)),
        DimExpr::Mul(a, b) => mul_dim(eval_atom(a, lens)?, eval_atom(b, lens)?),
    }
}

/// Element count of a materialized shape computed with checked arithmetic.
pub fn numel(shape: &[i64]) -> Result<u64, RumError> {
    checked_prod_u64(shape)
}

/// Format a type shape product into u64 with checked arithmetic.
#[cfg(not(kani))]
fn overflow_shape_err(shape: &[i64], acc: u64, factor: u64) -> RumError {
    let product = (acc as u128) * (factor as u128);
    RumError::layout(
        "R0401",
        format!("dimension overflow for shape {shape:?}: product {product} exceeds u64"),
        "Factor the type into smaller components.",
    )
}

#[cfg(kani)]
use crate::kani_support::overflow_shape_err;

pub fn checked_prod_u64(shape: &[i64]) -> Result<u64, RumError> {
    let mut acc: u64 = 1;
    for &d in shape {
        let ud = u64::try_from(d).map_err(|_| {
            RumError::layout("R0401", "negative dimension in shape", "Factor the type.")
        })?;
        acc = acc
            .checked_mul(ud)
            .ok_or_else(|| overflow_shape_err(shape, acc, ud))?;
    }
    Ok(acc)
}
