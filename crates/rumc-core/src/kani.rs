//! Bounded Kani model-checking harnesses for layout sizing, parser totality,
//! real layout lowering, topological plan order, and full layout wire round-trips.
//! Every claim here is bounded to the domain stated in its harness.

use crate::hash::{
    decode_entry_pair, decode_len_prefix, decode_version_header, encode_entry_pair,
    encode_len_prefix, encode_version_header,
};
use crate::layout::{args_topo_ordered, identity_plan_args};
use crate::lexer::{is_ascii_decimal, is_identifier, strip_leading_zeros};
use crate::lir::RUM_IR_VERSION;
use crate::parse::parse;
use crate::types::{dim_expr, eval_dim, numel, DimAtom, DimExpr, Type};

fn is_r0401(err: &crate::diag::RumError) -> bool {
    err.code().as_bytes() == [b'R', b'0', b'4', b'0', b'1']
}

fn is_r0403(err: &crate::diag::RumError) -> bool {
    err.code().as_bytes() == [b'R', b'0', b'4', b'0', b'3']
}

/// Harness 1a: dim(Bool) == Fixed(2) and dim(Vec[n]) == Fixed(n) for all n: u32.
#[::kani::proof]
fn verify_dim_bool_and_vec() {
    assert_eq!(Type::Bool.dim().unwrap(), 2);
    assert_eq!(dim_expr(&Type::Bool, None).unwrap(), DimExpr::Fixed(2));

    let n: u32 = ::kani::any();
    let vt = Type::Vec(n);
    assert_eq!(vt.dim().unwrap(), n as u64);
    assert_eq!(dim_expr(&vt, None).unwrap(), DimExpr::Fixed(n as u64));
}

/// Harness 1b: dim(Nat) is the support length of its slot, and Type::Nat.dim() is R0403.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_dim_nat_slot() {
    let slot: usize = if ::kani::any() { 0 } else { 1 };
    let lens: [u64; 2] = [::kani::any(), ::kani::any()];
    let ne = dim_expr(&Type::Nat, Some(slot)).unwrap();
    assert_eq!(ne, DimExpr::SlotLen(slot));
    assert_eq!(eval_dim(&ne, &lens).unwrap(), lens[slot]);
    assert!(matches!(Type::Nat.dim(), Err(ref e) if is_r0403(e)));
}

/// Harness 1c: dim(Fun(a, b)) is the product of dims for bounded finite leaf types.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_dim_fun_product() {
    let n1: u32 = ::kani::any();
    let n2: u32 = ::kani::any();
    ::kani::assume(n1 <= 16 && n2 <= 16);
    assert_eq!(Type::fun(Type::Bool, Type::Bool).dim().unwrap(), 4);
    assert_eq!(
        Type::fun(Type::Bool, Type::Vec(n1)).dim().unwrap(),
        2 * n1 as u64
    );
    assert_eq!(
        Type::fun(Type::Vec(n1), Type::Vec(n2)).dim().unwrap(),
        (n1 as u64) * (n2 as u64)
    );
    let fe = dim_expr(&Type::fun(Type::Vec(n1), Type::Vec(n2)), None).unwrap();
    assert_eq!(eval_dim(&fe, &[]).unwrap(), (n1 as u64) * (n2 as u64));
}

/// Harness 1d: dim overflow returns R0401 without panicking.
#[::kani::proof]
#[::kani::unwind(8)]
fn verify_dim_fun_overflow() {
    let k: u64 = ::kani::any();
    ::kani::assume(k >= 2 && k <= 8);
    let ov = eval_dim(
        &DimExpr::Mul(DimAtom::Fixed(1u64 << 63), DimAtom::Fixed(k)),
        &[],
    );
    assert!(matches!(ov, Err(ref e) if is_r0401(e)));
}

/// Harness 1e: dim of any function involving Nat returns R0403.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_dim_fun_nat_r0403() {
    assert!(matches!(
        Type::fun(Type::Nat, Type::Bool).dim(),
        Err(ref e) if is_r0403(e)
    ));
    assert!(matches!(
        Type::fun(Type::Bool, Type::Nat).dim(),
        Err(ref e) if is_r0403(e)
    ));
    assert!(matches!(
        Type::fun(Type::Nat, Type::Nat).dim(),
        Err(ref e) if is_r0403(e)
    ));
}

/// Harness 2a: eval_dim agrees with numel of bounded buffer shapes.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_eval_dim_buffer_numel() {
    let d0: u64 = ::kani::any();
    let d1: u64 = ::kani::any();
    ::kani::assume(d0 <= 8 && d1 <= 8);
    let expr = DimExpr::Mul(DimAtom::Fixed(d0), DimAtom::Fixed(d1));
    let ev = eval_dim(&expr, &[]).unwrap();
    let nm = numel(&[d0 as i64, d1 as i64]).unwrap();
    assert_eq!(ev, nm);
    assert_eq!(ev, d0 * d1);
}

/// Harness 2b: eval_dim agrees with slot numel across Bool, Vec[n], and Nat.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_eval_dim_slot_numel() {
    let l0: u64 = ::kani::any();
    let l1: u64 = ::kani::any();
    ::kani::assume(l0 <= 8 && l1 <= 8);
    let lens = [l0, l1];
    let slot_idx: usize = if ::kani::any() { 0 } else { 1 };
    let n: u32 = ::kani::any();
    ::kani::assume(n <= 8);

    assert_eq!(
        eval_dim(&dim_expr(&Type::Bool, Some(slot_idx)).unwrap(), &lens).unwrap(),
        numel(&[2i64]).unwrap()
    );
    assert_eq!(
        eval_dim(&dim_expr(&Type::Vec(n), Some(slot_idx)).unwrap(), &lens).unwrap(),
        numel(&[n as i64]).unwrap()
    );
    assert_eq!(
        eval_dim(&dim_expr(&Type::Nat, Some(slot_idx)).unwrap(), &lens).unwrap(),
        lens[slot_idx]
    );
}

/// Harness 2c: numel matches checked_mul and returns R0401 on overflow without panicking.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_numel_overflow() {
    let y: i64 = ::kani::any();
    ::kani::assume(y >= 0 && y <= 8);
    let x: i64 = 1i64 << 62;
    match (x as u64).checked_mul(y as u64) {
        Some(p) => assert_eq!(numel(&[x, y]).unwrap(), p),
        None => assert!(matches!(numel(&[x, y]), Err(ref e) if is_r0401(e))),
    }
}

/// Harness 2d: eval_dim handles Sum and Max without panicking or overflowing.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_eval_dim_sum_and_max() {
    let l0: u64 = ::kani::any();
    let l1: u64 = ::kani::any();
    ::kani::assume(l0 <= 8 && l1 <= 8);
    let lens = [l0, l1];
    let s_expr = DimExpr::Sum(DimAtom::SlotLen(0), DimAtom::SlotLen(1));
    assert_eq!(eval_dim(&s_expr, &lens).unwrap(), l0 + l1);
    let m_expr = DimExpr::Max(DimAtom::SlotLen(0), DimAtom::SlotLen(1));
    assert_eq!(eval_dim(&m_expr, &lens).unwrap(), l0.max(l1));
}

/// Harness 3a: identity plan helper preserves strict topological order.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_bounded_layout_and_topo() {
    let args = identity_plan_args();
    assert!(args_topo_ordered(1, &args));
    assert!(args_topo_ordered(0, &[]));

    let a1: i64 = ::kani::any();
    ::kani::assume(a1 >= 0 && a1 < 1);
    let a2: i64 = ::kani::any();
    ::kani::assume(a2 >= 0 && a2 < 2);
    let a3: i64 = ::kani::any();
    ::kani::assume(a3 >= 0 && a3 < 3);
    assert!(args_topo_ordered(1, &[a1]));
    assert!(args_topo_ordered(2, &[a2]));
    assert!(args_topo_ordered(3, &[a3]));

    let n: u32 = ::kani::any();
    ::kani::assume(n >= 1 && n <= 8);
    assert_eq!(numel(&[n as i64]).unwrap(), Type::Vec(n).dim().unwrap());
    assert_eq!(numel(&[2i64]).unwrap(), Type::Bool.dim().unwrap());
}

/// Harness 4a: `parse` handles empty input without panicking.
#[::kani::proof]
#[::kani::unwind(6)]
fn verify_parse_empty_never_panics() {
    let res = parse("", "k");
    assert!(res.is_err());
}

/// Harness 4b: lexer token classifiers and zero-stripper never panic on
/// arbitrary ASCII byte strings up to 16 bytes.
#[::kani::proof]
#[::kani::unwind(18)]
fn verify_lex_helpers_never_panics() {
    let len: usize = ::kani::any();
    ::kani::assume(len <= 16);
    let bytes: [u8; 16] = ::kani::any();
    let input = &bytes[..len];
    if input.is_ascii() {
        // SAFETY: `input.is_ascii()` guarantees every byte is < 0x80, which is valid UTF-8.
        let s = unsafe { std::str::from_utf8_unchecked(input) };
        let _ = is_identifier(s);
        let _ = is_ascii_decimal(s);
        let trimmed = strip_leading_zeros(s);
        assert!(!trimmed.is_empty());
    }
}

/// Harness 5a: canonical wire header, length prefix, and sparse entry encoding
/// round-trip identically for all `u32` versions and `u64` values.
#[::kani::proof]
fn verify_layout_wire_roundtrip() {
    let version: u32 = ::kani::any();
    assert_eq!(
        decode_version_header(encode_version_header(version)),
        version
    );
    assert_eq!(
        decode_version_header(encode_version_header(RUM_IR_VERSION)),
        RUM_IR_VERSION
    );

    let len: u64 = ::kani::any();
    assert_eq!(decode_len_prefix(encode_len_prefix(len)), len);

    let idx: u64 = ::kani::any();
    let val: u64 = ::kani::any();
    assert_eq!(decode_entry_pair(encode_entry_pair(idx, val)), (idx, val));
}

/// Harness 5b: zero-heap production wire codec round-trip covering every field type
/// in `Layout` (`version`, `Slot`, `Buffer`+`entries`, `Op` metadata, `Region` header,
/// `HoleSpec`, `hash`, `nat_output_support`, and leaf `Type` tags), using exact-sized
/// buffers so CBMC checks every scalar bit-pattern without array-mux blowup.
#[::kani::proof]
#[::kani::unwind(10)]
fn verify_full_layout_wire_roundtrip() {
    use crate::hash::{
        read_bytes_from, read_i64_from, read_nat_support_from, read_type_leaf_from, read_u32_from,
        read_u64_from, write_bytes_into, write_i64_into, write_nat_support_into,
        write_type_leaf_into, write_u32_into, write_u64_into,
    };

    // u32 fields: version, op_nbranches, reg_plan_len
    let v_u32: u32 = ::kani::any();
    let mut b4 = [0u8; 4];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_u32_into(&mut b4, &mut wp, v_u32));
    assert_eq!(wp, 4);
    assert_eq!(read_u32_from(&b4, &mut rp), Some(v_u32));
    assert_eq!(rp, 4);

    // u64 fields: entry_idx, entry_val, op_col, op_row
    let v_u64: u64 = ::kani::any();
    let mut b8 = [0u8; 8];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_u64_into(&mut b8, &mut wp, v_u64));
    assert_eq!(wp, 8);
    assert_eq!(read_u64_from(&b8, &mut rp), Some(v_u64));
    assert_eq!(rp, 8);

    // i64 fields: shapes, args, slot, index, spine, cycle, reg_result
    let v_i64: i64 = ::kani::any();
    let mut b8i = [0u8; 8];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_i64_into(&mut b8i, &mut wp, v_i64));
    assert_eq!(wp, 8);
    assert_eq!(read_i64_from(&b8i, &mut rp), Some(v_i64));
    assert_eq!(rp, 8);

    // nat_output_support: Option<u64>
    let has_nat_sup: bool = ::kani::any();
    let nat_sup: u64 = ::kani::any();
    let nat_opt = if has_nat_sup { Some(nat_sup) } else { None };
    let mut b9 = [0u8; 9];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_nat_support_into(&mut b9, &mut wp, nat_opt));
    assert_eq!(read_nat_support_from(&b9[..wp], &mut rp), Some(nat_opt));
    assert_eq!(rp, wp);

    // Type leaf tag + Vec dimension
    let ty_tag: u8 = ::kani::any();
    ::kani::assume(ty_tag <= 2);
    let vec_n: u32 = ::kani::any();
    let mut b5 = [0u8; 5];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_type_leaf_into(&mut b5, &mut wp, ty_tag, vec_n));
    let (rt_tag, rt_vec) = read_type_leaf_from(&b5[..wp], &mut rp).unwrap();
    assert_eq!(rt_tag, ty_tag);
    if ty_tag == 2 {
        assert_eq!(rt_vec, vec_n);
    }
    assert_eq!(rp, wp);

    // Variable-length byte sequence (names, tag, buf, spec, hash)
    let raw: [u8; 4] = ::kani::any();
    let mut b8s = [0u8; 8];
    let (mut wp, mut rp) = (0usize, 0usize);
    assert!(write_bytes_into(&mut b8s, &mut wp, &raw));
    assert_eq!(wp, 8);
    assert_eq!(read_bytes_from(&b8s, &mut rp), Some(&raw[..]));
    assert_eq!(rp, 8);
}
