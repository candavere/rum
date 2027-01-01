use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};

use rumc::ast::{Expr, HoleSpec};
use rumc::check::check;
use rumc::hash::{
    canonical, decode_layout, decode_len_prefix, encode_layout, encode_len_prefix,
    encoded_layout_len, read_nat_support_from, read_type_leaf_from, read_u64_from,
    write_bytes_into, write_i64_into, write_nat_support_into, write_type_leaf_into, write_u32_into,
    write_u64_into,
};
use rumc::layout::{
    args_topo_ordered, identity_plan_args, make_layout, make_layout_core, LayoutConfig,
};
use rumc::lexer::{lex, parse_u32_ascii};
use rumc::lir::{
    show, verify_lir, verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION,
};
use rumc::lir_opt::{finish, with_powers};
use rumc::lower::{coordinates, lower_raw, Budget};
use rumc::normalize::{expose_inputs, multilinear_slots, normalize, normalize_with_hook};
use rumc::parse::parse;
use rumc::smallmap::{SmallMap, SmallSet};
use rumc::tir::{NodeId, TirKind, TypedProgram};
use rumc::types::{eval_dim, CtxArena, DimAtom, DimExpr, Type, TypeArena};
use rumc::verify::{verify_tir, verify_tir_fragment};
use rumc::Span;

fn hash_of<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

fn compile_checked(src: &str) -> TypedProgram {
    let prog = parse(src, "cov.rum").unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    check(&prog).unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"))
}

fn dummy_span(start: usize, end: usize) -> Span {
    Span::new("cov.rum", start, end)
}

#[test]
fn smallmap_and_smallset_full_api() {
    let mut m: SmallMap<u32, u32> = SmallMap::new();
    assert!(m.is_empty());
    assert_eq!(m.len(), 0);
    m.insert(1, 10);
    m.insert(2, 20);
    m.insert(3, 30);
    assert!(!m.is_empty());
    assert!(format!("{m:?}").contains("10"));
    assert_eq!(m.values().copied().collect::<Vec<_>>(), vec![10, 20, 30]);
    assert_eq!(m.insert(2, 26), Some(20));
    assert_eq!(m.get(&2), Some(&26));
    let mut m2 = m.clone();
    assert_eq!(hash_of(&m), hash_of(&m2));
    m2.insert(4, 40);
    assert_ne!(hash_of(&m), hash_of(&m2));
    m.retain(|&k, _| k != 1);
    assert_eq!(m.len(), 2);
    assert!(!m.contains_key(&1));
    m.clear();
    assert!(m.is_empty());

    let mut s1: SmallSet<u32> = SmallSet::new();
    s1.insert(1);
    s1.insert(3);
    let mut s2: SmallSet<u32> = SmallSet::new();
    s2.extend([2u32, 4u32]);
    assert!(s1.iter().all(|k| !s2.contains(k)));
    assert!(format!("{s1:?}").contains('1'));
    assert_ne!(hash_of(&s1), hash_of(&s2));
    assert_eq!(s1.iter().copied().collect::<Vec<_>>(), vec![1, 3]);
    let u: SmallSet<u32> = s1.iter().chain(s2.iter()).copied().collect();
    assert_eq!(u.into_iter().collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    let refs: Vec<u32> = (&s1).into_iter().copied().collect();
    assert_eq!(refs, vec![1, 3]);
    let mut s3 = s2.clone();
    s3.insert(3);
    assert!(s1.contains(&3) && s3.contains(&3));
    let owned: Vec<u32> = s2.into_iter().collect();
    assert_eq!(owned, vec![2, 4]);
}

#[test]
fn tir_pretty_and_root_node() {
    let src = "def f : Bool -> Nat -> Nat = fun x: Bool. fun n: Nat. if x then iter n { zero => zero; succ y => succ y } else iter n { zero => zero; succ y => (fun z: Bool. if z then succ y else y) true }";
    let tp = compile_checked(src);
    assert_eq!(tp.root_node().map(|n| n.kind), Some(TirKind::Fun));
    let text = tp.pretty();
    assert!(text.contains("fun x: Bool."));
    assert!(text.contains("if "));
    assert!(text.contains("iter "));
    assert!(text.contains("succ "));
    assert!(text.contains("zero"));
    assert!(text.contains("true"));
    assert!(text.contains('('));
}

#[test]
fn types_ordering_hashing_arenas_and_dim_overflow() {
    let mut set: HashSet<Type> = HashSet::new();
    let v2 = Type::Vec(2);
    let v3 = Type::Vec(3);
    let f1 = Type::fun(Type::Bool, Type::Nat);
    let f2 = Type::fun(Type::Nat, Type::Bool);
    assert_ne!(v2, v3);
    assert_eq!(v2.partial_cmp(&v3), Some(std::cmp::Ordering::Less));
    assert_eq!(v3.cmp(&v2), std::cmp::Ordering::Greater);
    assert_eq!(Type::Bool.cmp(&Type::Nat), std::cmp::Ordering::Less);
    assert_eq!(Type::Nat.cmp(&v2), std::cmp::Ordering::Less);
    assert_eq!(v3.cmp(&f1), std::cmp::Ordering::Less);
    assert_eq!(f1.cmp(&f2), std::cmp::Ordering::Less);
    set.insert(Type::Bool);
    set.insert(Type::Nat);
    set.insert(v2.clone());
    set.insert(v3.clone());
    set.insert(f1.clone());
    assert_eq!(set.len(), 5);
    assert!(set.contains(&v2));
    assert!(!set.contains(&Type::Vec(4)));

    let mut ta = TypeArena::new();
    let tid = ta.intern(Type::Bool);
    assert_eq!(ta.types().len(), 1);
    assert_eq!(ta.types()[tid.0 as usize], Type::Bool);

    let mut ca = CtxArena::new();
    let cid = ca.intern(vec![1, 2]);
    assert_eq!(ca.ctxs().len(), 1);
    assert_eq!(ca.ctxs()[cid.0 as usize], vec![1, 2]);

    let err = eval_dim(
        &DimExpr::Mul(DimAtom::Fixed(u64::MAX), DimAtom::Fixed(2)),
        &[],
    )
    .unwrap_err();
    assert_eq!(err.code(), "R0401");
    let ok = eval_dim(&DimExpr::Mul(DimAtom::Fixed(7), DimAtom::SlotLen(0)), &[6]).unwrap();
    assert_eq!(ok, 42);
}

#[test]
fn layout_helpers_and_extern_route() {
    assert_eq!(identity_plan_args(), [0]);
    assert!(args_topo_ordered(2, &[0, 1]));
    assert!(!args_topo_ordered(2, &[0, 2]));
    assert!(!args_topo_ordered(2, &[-1]));
    assert!(args_topo_ordered(0, &[]));

    let src = "extern h : Bool -> Bool\ndef f : Bool -> Bool = fun x: Bool. h x";
    let tp = compile_checked(src);
    let core = make_layout_core(&tp, &LayoutConfig::default()).unwrap();
    assert!(core.hash.is_empty());
    assert_eq!(core.holes.len(), 1);
    let full = make_layout(&tp, &LayoutConfig::default()).unwrap();
    assert!(!full.hash.is_empty());
    verify_lir(&full).unwrap();
}

#[test]
fn ast_expr_equality_and_parse_depth_limit() {
    let mut a = Expr::new("var", dummy_span(0, 1));
    a.name = Some("x".to_string());
    let mut b = a.clone();
    assert_eq!(a, b);
    b.param = Some(Type::Bool);
    assert_ne!(a, b);
    b.param = None;
    b.children.push(Expr::new("bool", dummy_span(0, 1)));
    assert_ne!(a, b);
    b.children.clear();
    b.name = Some("z".to_string());
    assert_ne!(a, b);

    let ok_src = format!("def f : Bool = {}true{}", "(".repeat(100), ")".repeat(100));
    assert!(parse(&ok_src, "depth.rum").is_ok());
    let over_src = format!(
        "def f : Bool = {}true{}",
        "(".repeat(16385),
        ")".repeat(16385)
    );
    let err = parse(&over_src, "depth.rum").unwrap_err();
    assert_eq!(err.code(), "R0001");
}

#[test]
fn check_earliest_overlap_and_capture_spans() {
    let src_overlap = "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then (if b then a else a) else b";
    let p = parse(src_overlap, "ov.rum").unwrap();
    let e = check(&p).unwrap_err();
    assert_eq!(e.code(), "R0201");

    let src_cap = "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. iter zero { zero => true; succ i => if i then (if b then a else a) else (if a then b else b) }";
    let p3 = parse(src_cap, "cap.rum").unwrap();
    let e3 = check(&p3).unwrap_err();
    assert_eq!(e3.code(), "R0208");
}

#[test]
fn lexer_ascii_and_unicode_edge_cases() {
    assert_eq!(parse_u32_ascii("0"), Some(0));
    assert_eq!(parse_u32_ascii("0000"), Some(0));
    assert_eq!(parse_u32_ascii("00042"), Some(42));
    assert_eq!(parse_u32_ascii("4294967295"), Some(u32::MAX));
    assert_eq!(parse_u32_ascii("4294967296"), None);
    assert_eq!(parse_u32_ascii("00000000004294967295"), Some(u32::MAX));

    let toks = lex(
        "  # line1\r\n  # line2\n_id -> => 4294967295 true # eof",
        "a.rum",
    )
    .unwrap();
    let vals: Vec<&str> = toks.iter().map(|t| t.value).collect();
    assert_eq!(vals, vec!["_id", "->", "=>", "4294967295", "true", ""]);
    assert!(lex("4294967296", "a.rum").is_err());

    let uni = "# caf\u{00e9}\r\n  # c2\n_abc1 -> => 4294967295 x_2 - = # fin";
    let utoks = lex(uni, "u.rum").unwrap();
    let uvals: Vec<&str> = utoks.iter().map(|t| t.value).collect();
    assert_eq!(
        uvals,
        vec!["_abc1", "->", "=>", "4294967295", "x_2", "-", "=", ""]
    );
    assert!(lex("# \u{00e9}\n4294967296", "u.rum").is_err());
    assert!(lex("1\u{00e9}", "u.rum").is_err());
    assert!(lex("1_a", "u.rum").is_err());
}

#[test]
fn normalize_opaque_commute_and_budgets() {
    let tp = compile_checked("def f : Bool -> Bool = fun x: Bool. if x then true else false");
    let slots = multilinear_slots(&tp).unwrap();
    assert_eq!(slots.len(), 1);
    let mut hits = 0usize;
    let mut hook = |_p: &TypedProgram,
                    _n: NodeId,
                    _t: &Type,
                    _c: &[u32],
                    _b: &BTreeMap<u32, (String, Type)>| {
        hits += 1;
        Ok(())
    };
    let norm = normalize_with_hook(&tp, 1 << 16, 1 << 20, Some(&mut hook)).unwrap();
    verify_tir(&norm).unwrap();
    assert_eq!(hits, 0);

    let tp_comm = compile_checked("def f : Bool -> Bool = fun x: Bool. (if x then (fun y: Bool. y) else (fun y: Bool. if y then false else true)) true");
    let norm_comm = normalize(&tp_comm, 1 << 16, 1 << 20).unwrap();
    verify_tir(&norm_comm).unwrap();

    let tp_beta = compile_checked("def f : Bool = (fun x: Bool. if x then false else true) true");
    let mut b_hits = 0usize;
    let mut b_hook = |_p: &TypedProgram,
                      _n: NodeId,
                      _t: &Type,
                      _c: &[u32],
                      _b: &BTreeMap<u32, (String, Type)>| {
        b_hits += 1;
        Ok(())
    };
    let norm_beta = normalize_with_hook(&tp_beta, 1 << 16, 1 << 20, Some(&mut b_hook)).unwrap();
    assert!(b_hits >= 1);
    verify_tir(&norm_beta).unwrap();

    let tp_err = normalize(&tp_beta, 0, 1 << 20);
    assert_eq!(tp_err.unwrap_err().code(), "R0405");

    let tp_ext = compile_checked("extern h : Bool -> Bool\ndef f : Bool -> Bool = fun x: Bool. h (if x then true else false)");
    let norm_ext = normalize(&tp_ext, 1 << 16, 1 << 20).unwrap();
    verify_tir(&norm_ext).unwrap();

    let tp_big = compile_checked("def f : (Vec[10] -> Vec[10]) -> Vec[10] -> Vec[10] = fun g: Vec[10] -> Vec[10]. fun x: Vec[10]. (fun k: Vec[10] -> Vec[10]. k x) g");
    let norm_big = normalize(&tp_big, 1 << 16, 4).unwrap();
    verify_tir(&norm_big).unwrap();

    let tp_iter =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let exp = expose_inputs(&tp_iter).unwrap();
    verify_tir(&exp).unwrap();
    verify_tir(&expose_inputs(&compile_checked("def f : Bool = true")).unwrap()).unwrap();

    let tp_ok = compile_checked("def f : Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. if (if a then b else (if b then false else true)) then c else c");
    let _ = normalize(&tp_ok, 1 << 16, 1 << 20).unwrap();
}

#[test]
fn verify_tir_rejects_targeted_corruptions() {
    let valid = compile_checked("def f : Bool -> Bool = fun x: Bool. x");
    verify_tir(&valid).unwrap();

    let mut t = valid.clone();
    t.shared.insert(999);
    assert!(verify_tir(&t).is_err());

    let mut t = valid.clone();
    t.nodes[0].span.filename = "other.rum".to_string();
    assert!(verify_tir(&t).is_err());
    let mut t = valid.clone();
    t.nodes[0].span.start = t.nodes[0].span.end;
    assert!(verify_tir(&t).is_err());
    let mut t = valid.clone();
    t.nodes[0].span.end = t.source.len() + 10;
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("extern h : Bool -> Bool\ndef f : Bool -> Bool = fun x: Bool. h x");
    t.externs.push(HoleSpec {
        name: "h".to_string(),
        in_type: Type::Bool,
        out_type: Type::Bool,
    });
    assert!(verify_tir(&t).is_err());
    let mut t = valid.clone();
    t.externs.push(HoleSpec {
        name: "1bad".to_string(),
        in_type: Type::Bool,
        out_type: Type::Bool,
    });
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("def f : Nat = 42");
    t.nodes[0].name = Some("99999999999".to_string());
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Nat = 42");
    t.nodes[0].name = Some("4294967296".to_string());
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Nat = zero");
    let bool_ty = t.types.intern(Type::Bool);
    t.nodes[0].ty = bool_ty;
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Bool = true");
    let nat_ty = t.types.intern(Type::Nat);
    t.nodes[0].ty = nat_ty;
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Nat = succ zero");
    let r = t.root.0 as usize;
    t.nodes[r].ty = t.types.intern(Type::Bool);
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked(
        "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then b else b",
    );
    let root_id = t.root.0 as usize;
    let body_id = t.nodes[root_id].children[0].0 as usize;
    let inner_body = t.nodes[body_id].children[0].0 as usize;
    let bad_ctx = t.contexts.intern_sorted(vec![1, 0]);
    t.nodes[inner_body].ctx = bad_ctx;
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked(
        "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then b else b",
    );
    let r = t.root.0 as usize;
    let inner = t.nodes[r].children[0].0 as usize;
    t.nodes[inner].binder = Some(0);
    t.nodes[r].binder = Some(0);
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Bool -> Bool = fun a: Bool. a");
    let r = t.root.0 as usize;
    t.nodes[r].binder = None;
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Bool -> Bool = fun a: Bool. a");
    let r = t.root.0 as usize;
    let body = t.nodes[r].children[0].0 as usize;
    t.nodes[body].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    let mut t =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let r = t.root.0 as usize;
    let it = t.nodes[r].children[0].0 as usize;
    let base = t.nodes[it].children[1].0 as usize;
    t.nodes[base].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());
    let mut t =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let r = t.root.0 as usize;
    let it = t.nodes[r].children[0].0 as usize;
    t.nodes[it].binder = t.nodes[r].binder;
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("def f : Bool -> Bool = fun c: Bool. if c then true else false");
    let r = t.root.0 as usize;
    let ifn = t.nodes[r].children[0].0 as usize;
    let no = t.nodes[ifn].children[2].0 as usize;
    t.nodes[no].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("def f : Bool = (fun x: Bool. x) true");
    let r = t.root.0 as usize;
    let arg = t.nodes[r].children[1].0 as usize;
    t.nodes[arg].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    let tp = compile_checked("def f : Bool = true");
    let empty: BTreeMap<u32, (String, Type)> = BTreeMap::new();
    verify_tir_fragment(&tp, tp.root, &Type::Bool, &[], &empty).unwrap();
    assert!(verify_tir_fragment(&tp, tp.root, &Type::Nat, &[], &empty).is_err());
}

#[test]
fn hash_wire_primitives_and_exact_encoded_len() {
    assert_eq!(
        decode_len_prefix(encode_len_prefix(0x1234_5678_9abc_def0)),
        0x1234_5678_9abc_def0
    );

    let mut buf = [0u8; 32];
    let mut pos = 0;
    assert!(write_u32_into(&mut buf, &mut pos, 7));
    assert!(write_u64_into(&mut buf, &mut pos, 0x0102_0304_0506_0708));
    assert!(write_i64_into(&mut buf, &mut pos, -12345));
    assert!(write_bytes_into(&mut buf, &mut pos, b"hi"));
    let mut rpos = 4;
    assert_eq!(read_u64_from(&buf, &mut rpos), Some(0x0102_0304_0506_0708));
    let mut tiny = [0u8; 2];
    let mut tp = 0;
    assert!(!write_u32_into(&mut tiny, &mut tp, 1));
    assert!(!write_u64_into(&mut tiny, &mut tp, 1));
    assert!(!write_i64_into(&mut tiny, &mut tp, 1));
    assert!(!write_bytes_into(&mut tiny, &mut tp, b"abcd"));

    let mut ns_buf = [0u8; 16];
    let mut p = 0;
    assert!(write_nat_support_into(&mut ns_buf, &mut p, None));
    assert!(write_nat_support_into(&mut ns_buf, &mut p, Some(99)));
    let mut rp = 0;
    assert_eq!(read_nat_support_from(&ns_buf, &mut rp), Some(None));
    assert_eq!(read_nat_support_from(&ns_buf, &mut rp), Some(Some(99)));
    let bad_tag = [9u8; 4];
    let mut bp = 0;
    assert_eq!(read_nat_support_from(&bad_tag, &mut bp), None);
    let mut short = [0u8; 0];
    let mut sp = 0;
    assert!(!write_nat_support_into(&mut short, &mut sp, None));

    let mut tl_buf = [0u8; 16];
    let mut p = 0;
    assert!(write_type_leaf_into(&mut tl_buf, &mut p, 0, 0));
    assert!(write_type_leaf_into(&mut tl_buf, &mut p, 1, 0));
    assert!(write_type_leaf_into(&mut tl_buf, &mut p, 2, 13));
    assert!(!write_type_leaf_into(&mut tl_buf, &mut p, 3, 0));
    let mut rp = 0;
    assert_eq!(read_type_leaf_from(&tl_buf, &mut rp), Some((0, 0)));
    assert_eq!(read_type_leaf_from(&tl_buf, &mut rp), Some((1, 0)));
    assert_eq!(read_type_leaf_from(&tl_buf, &mut rp), Some((2, 13)));
    assert_eq!(read_type_leaf_from(&tl_buf, &mut rp), None);
    assert!(!write_type_leaf_into(&mut short, &mut sp, 0, 0));

    let nested_ty = Type::fun(Type::fun(Type::Bool, Type::Nat), Type::Vec(3));
    let region = Region {
        params: vec![Slot {
            name: "p".to_string(),
            ty: Type::Nat,
            shape: vec![1],
        }],
        plan: vec![
            Op::simple("Param", vec![], vec![1])
                .with_slot(0)
                .with_ty(Type::Nat),
            Op::simple("ConstTensor", vec![], vec![2])
                .with_buf("b0")
                .with_ty(Type::Bool),
        ],
        result: 0,
    };
    let mut unfold_op = Op::simple("Unfold", vec![0], vec![1])
        .with_ty(Type::Nat)
        .with_buf("powers_0")
        .with_cycle(1);
    unfold_op.branches = vec![region.clone()];
    let mut cc_op = Op::simple("ContractCaptured", vec![0], vec![2]).with_ty(Type::Bool);
    cc_op.rows = vec![vec![0, 1], vec![1, 0]];
    cc_op.spine = 1;
    let mut cf_op = Op::simple("ContractFactors", vec![0], vec![2]).with_ty(Type::Bool);
    cf_op.rows = vec![vec![0, 0]];
    cf_op.spine = 1;
    let mut cs_op = Op::simple("ContractStatic", vec![0], vec![2]).with_ty(Type::Bool);
    cs_op.columns = vec![0, 2];
    let mut lam_op = Op::simple("LambdaRegion", vec![0], vec![2]).with_ty(nested_ty.clone());
    lam_op.branches = vec![region.clone()];
    let mut if_op = Op::simple("IfRegion", vec![0], vec![2]).with_ty(Type::Bool);
    if_op.branches = vec![region.clone(), region];
    let ein_op = Op::simple("Einsum", vec![0], vec![2]).with_spec("...i->...i");

    let layout = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: nested_ty.clone(),
            shape: vec![2, 3],
        }],
        output: Slot {
            name: "out".to_string(),
            ty: Type::Vec(3),
            shape: vec![3],
        },
        buffers: vec![Buffer {
            name: "b0".to_string(),
            shape: vec![2],
            entries: vec![(0, 1)],
        }],
        plan: vec![
            Op::simple("Input", vec![], vec![2, 3])
                .with_slot(0)
                .with_ty(nested_ty),
            unfold_op,
            cc_op,
            cf_op,
            cs_op,
            lam_op,
            if_op,
            ein_op,
            Op::simple("Output", vec![0], vec![3]).with_ty(Type::Vec(3)),
        ],
        holes: vec![HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Nat,
        }],
        hash: "abc".to_string(),
        nat_output_support: Some(5),
    };
    let encoded = encode_layout(&layout);
    assert_eq!(encoded_layout_len(&layout), encoded.len());
    let decoded = decode_layout(&encoded).unwrap();
    assert_eq!(decoded, layout);
    let canon = canonical(&layout).unwrap();
    let canon_s = std::str::from_utf8(&canon).unwrap();
    assert!(canon_s.contains("Unfold"));
    assert!(canon_s.contains("ContractCaptured"));
    assert!(canon_s.contains("ContractFactors"));
    assert!(canon_s.contains("ContractStatic"));
    assert!(canon_s.contains("LambdaRegion"));
    assert!(canon_s.contains("Einsum"));

    let mut no_nat = layout.clone();
    no_nat.nat_output_support = None;
    assert_eq!(encoded_layout_len(&no_nat), encode_layout(&no_nat).len());
}

#[test]
fn lir_show_and_verify_error_matrix() {
    let base_layout = make_layout(
        &compile_checked("def f : Bool -> Bool = fun x: Bool. x"),
        &LayoutConfig::default(),
    )
    .unwrap();
    assert!(base_layout.to_json().unwrap().contains("version"));

    let mut rich = base_layout.clone();
    rich.holes.push(HoleSpec {
        name: "h".to_string(),
        in_type: Type::Bool,
        out_type: Type::Bool,
    });
    rich.plan = vec![
        Op::simple("Input", vec![], vec![]).with_slot(0),
        Op::simple("Basis", vec![], vec![2]).with_index(1),
        Op::simple("ConstTensor", vec![], vec![2]).with_buf("b"),
        Op::simple("Einsum", vec![1], vec![2]).with_spec("...i->...i"),
        {
            let mut u = Op::simple("Unfold", vec![0], vec![1])
                .with_buf("p")
                .with_cycle(2);
            u.branches = vec![Region {
                params: vec![Slot {
                    name: "s".to_string(),
                    ty: Type::Nat,
                    shape: vec![1],
                }],
                plan: vec![Op::simple("Param", vec![], vec![1]).with_slot(0)],
                result: 0,
            }];
            u
        },
        Op::simple("Unfold", vec![0], vec![1]),
        Op::simple("Hole", vec![0], vec![2]).with_slot(0),
        Op::simple("Hole", vec![0], vec![2]).with_slot(99),
        {
            let mut l = Op::simple("LambdaRegion", vec![0], vec![2, 2]);
            l.branches = vec![Region {
                params: vec![],
                plan: vec![Op::simple("Param", vec![], vec![1]).with_slot(0)],
                result: 0,
            }];
            l
        },
    ];
    let text = show(&rich);
    assert!(text.contains("powers=p cycle=2"));
    assert!(text.contains("column:"));
    assert!(text.contains("step:"));
    assert!(text.contains('h'));
    assert!(text.contains("()"));
    assert!(text.contains("(2,)"));
    assert!(text.contains("(2, 2)"));

    let mut bad = base_layout.clone();
    bad.version = RUM_IR_VERSION + 1;
    assert!(verify_lir_unsealed(&bad).is_err());

    let mut bad = base_layout.clone();
    bad.holes = vec![
        HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Bool,
        },
        HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Bool,
        },
    ];
    assert!(verify_lir_unsealed(&bad).is_err());

    let mut bad = base_layout.clone();
    bad.plan[0].index = 3;
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_layout.clone();
    bad.plan[0].columns = vec![0];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_layout.clone();
    bad.plan[0].rows = vec![vec![0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_layout.clone();
    bad.plan[0].buf = "x".to_string();
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_layout.clone();
    bad.plan[0].cycle = 0;
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_layout.clone();
    bad.plan[0].spec = "...i->...i".to_string();
    assert!(verify_lir_unsealed(&bad).is_err());

    for spec in [
        "noslash",
        "...i,...j->...i",
        "i->i",
        "...1->...1",
        "...i->...j",
        "...ii->...i",
    ] {
        let l = Layout {
            version: RUM_IR_VERSION,
            inputs: vec![Slot {
                name: "x".to_string(),
                ty: Type::Vec(2),
                shape: vec![2],
            }],
            output: Slot {
                name: "y".to_string(),
                ty: Type::Vec(2),
                shape: vec![2],
            },
            buffers: vec![],
            plan: vec![
                Op::simple("Input", vec![], vec![2]).with_slot(0),
                Op::simple("Einsum", vec![0], vec![2]).with_spec(spec),
                Op::simple("Output", vec![1], vec![2]),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        };
        assert!(
            verify_lir_unsealed(&l).is_err(),
            "expected error for spec {spec}"
        );
    }

    let bad_add = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: Type::Vec(2),
            shape: vec![2],
        }],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Vec(2),
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2])
                .with_slot(0)
                .with_ty(Type::Vec(2)),
            Op::simple("Add", vec![0, 0], vec![3]).with_ty(Type::Vec(3)),
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Vec(2)),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_add).is_err());

    let bad_reshape = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: Type::Vec(2),
            shape: vec![2],
        }],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Vec(2),
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2])
                .with_slot(0)
                .with_ty(Type::Vec(2)),
            Op::simple("Reshape", vec![0], vec![3]).with_ty(Type::Vec(2)),
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Vec(2)),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_reshape).is_err());
}

#[test]
fn nat_lower_raw_lir_opt_and_budget_paths() {
    let tp =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let raw = lower_raw(&tp, 1 << 20, 1 << 16, 4096).unwrap();
    let opted = finish(raw.clone(), 4096, 1 << 20, 1 << 16).unwrap();
    verify_lir(&opted).unwrap();

    let tight = finish(raw, 4096, 4, 1 << 16).unwrap();
    verify_lir(&tight).unwrap();

    let b_layout = make_layout(
        &compile_checked("def f : Bool -> Bool = fun x: Bool. x"),
        &LayoutConfig::default(),
    )
    .unwrap();
    let b_out = finish(b_layout.clone(), 4096, 1 << 20, 1 << 16).unwrap();
    assert_eq!(b_out, b_layout);

    let tp_nat = compile_checked("def f : Nat = 3");
    let mut bud = Budget::new(&tp_nat, 100, 100, SmallSet::new(), 10).unwrap();
    let coords = coordinates(&tp_nat, tp_nat.root, &SmallMap::new(), &mut bud).unwrap();
    assert_eq!(coords, vec![3]);
    assert!(bud.has_nat(&tp_nat, tp_nat.root).unwrap());
    assert!(bud.check_support(10).is_ok());
    assert_eq!(bud.check_support(11).unwrap_err().code(), "R0404");
    bud.note_buffer("buf_a", 12);
    assert_eq!(bud.largest_buffer_name, "buf_a");
    assert_eq!(bud.largest_buffer_elems, 12);
    bud.note_buffer("buf_b", 5);
    assert_eq!(bud.largest_buffer_name, "buf_a");
    assert_eq!(bud.reserve(101).unwrap_err().code(), "R0402");
    assert!(bud.basis_step(99).is_ok());
    assert_eq!(bud.basis_step(1).unwrap_err().code(), "R0405");
    let mut plan = Vec::new();
    let op = Op::simple("Basis", vec![], vec![2]).with_index(0);
    bud.used = 100;
    assert_eq!(
        bud.emit_op(op.clone(), &mut plan).unwrap_err().code(),
        "R0405"
    );

    bud.power_ops = bud.ops;
    let unchanged = with_powers(op.clone(), &tp_nat, tp_nat.root, &mut bud).unwrap();
    assert_eq!(unchanged, op);

    let parity = compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => true; succ b => if b then false else true }");
    let p_lay = make_layout(&parity, &LayoutConfig::default()).unwrap();
    verify_lir(&p_lay).unwrap();
    assert!(show(&p_lay).contains("Unfold"));

    let add = compile_checked("def f : Nat -> Nat -> Nat = fun a: Nat. fun b: Nat. iter a { zero => b; succ x => succ x }");
    let a_lay = make_layout(&add, &LayoutConfig::default()).unwrap();
    verify_lir(&a_lay).unwrap();

    let hole_nat = compile_checked("extern h : Bool -> Bool\ndef f : Nat -> Bool = fun n: Nat. iter n { zero => true; succ b => h b }");
    let h_lay = make_layout(&hole_nat, &LayoutConfig::default()).unwrap();
    verify_lir(&h_lay).unwrap();

    let cap = compile_checked("def f : ((Bool -> Bool) -> Bool) -> (Bool -> Bool) -> Bool = fun f1: (Bool -> Bool) -> Bool. fun g: Bool -> Bool. f1 g");
    let c_lay = make_layout(&cap, &LayoutConfig::default()).unwrap();
    verify_lir(&c_lay).unwrap();

    let static_c = compile_checked(
        "def f : Bool = (fun f1: Bool -> Bool. f1 true) (fun x: Bool. if x then false else true)",
    );
    let s_lay = make_layout(&static_c, &LayoutConfig::default()).unwrap();
    verify_lir(&s_lay).unwrap();

    let nat_if = compile_checked("def f : Bool -> Nat -> Nat -> Nat = fun c: Bool. fun a: Nat. fun b: Nat. if c then iter a { zero => succ b; succ x => succ x } else iter a { zero => b; succ x => x }");
    let ni_lay = make_layout(&nat_if, &LayoutConfig::default()).unwrap();
    verify_lir(&ni_lay).unwrap();
}

#[test]
fn lir_verify_region_and_contraction_rejections() {
    let f_bool = Type::fun(Type::Bool, Type::Bool);
    let f_ho = Type::fun(f_bool.clone(), Type::Bool);

    // Valid ContractStatic, then invalid column / unsorted columns / wrong shape
    let base_static = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "f".to_string(),
            ty: f_ho.clone(),
            shape: vec![2, 4],
        }],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2, 4])
                .with_slot(0)
                .with_ty(f_ho.clone()),
            {
                let mut cs = Op::simple("ContractStatic", vec![0], vec![2]).with_ty(Type::Bool);
                cs.columns = vec![0];
                cs
            },
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&base_static).unwrap();
    let mut bad = base_static.clone();
    bad.plan[1].columns = vec![4];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_static.clone();
    bad.plan[1].shape = vec![3];
    assert!(verify_lir_unsealed(&bad).is_err());

    // Valid ContractFactors, then unsorted rows / wrong width / out-of-range
    let f2 = Type::fun(Type::Bool, f_bool.clone());
    let base_factors = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "f".to_string(),
                ty: f2.clone(),
                shape: vec![4, 2],
            },
            Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![4, 2])
                .with_slot(0)
                .with_ty(f2.clone()),
            Op::simple("Input", vec![], vec![2])
                .with_slot(1)
                .with_ty(Type::Bool),
            {
                let mut cf = Op::simple("ContractFactors", vec![0, 1], vec![2]).with_ty(Type::Bool);
                cf.spine = 2;
                cf.rows = vec![vec![0, 0, 0]];
                cf
            },
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&base_factors).unwrap();
    let mut bad = base_factors.clone();
    bad.plan[2].rows = vec![vec![1, 0, 0], vec![0, 0, 0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_factors.clone();
    bad.plan[2].rows = vec![vec![0, 0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_factors.clone();
    bad.plan[2].rows = vec![vec![2, 0, 0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_factors.clone();
    bad.plan[2].spine = 0;
    assert!(verify_lir_unsealed(&bad).is_err());

    // ContractCaptured: valid, then unsorted rows / bad spine / operand type mismatch
    let base_cap = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "f".to_string(),
                ty: f_ho.clone(),
                shape: vec![2, 4],
            },
            Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2, 4])
                .with_slot(0)
                .with_ty(f_ho.clone()),
            Op::simple("Input", vec![], vec![2])
                .with_slot(1)
                .with_ty(Type::Bool),
            {
                let mut cc =
                    Op::simple("ContractCaptured", vec![0, 1], vec![2]).with_ty(Type::Bool);
                cc.spine = 0;
                cc.rows = vec![vec![0, 0]];
                cc
            },
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&base_cap).unwrap();
    let mut bad = base_cap.clone();
    bad.plan[2].rows = vec![vec![1, 0], vec![0, 0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_cap.clone();
    bad.plan[2].rows = vec![vec![4, 0]];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = base_cap.clone();
    bad.plan[2].spine = 2;
    assert!(verify_lir_unsealed(&bad).is_err());

    // LambdaRegion validation: duplicate operand / missing branch / shape mismatch
    let lam_layout = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "n".to_string(),
                ty: Type::Nat,
                shape: vec![-1],
            },
            Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![-1])
                .with_slot(0)
                .with_ty(Type::Nat),
            Op::simple("Input", vec![], vec![2])
                .with_slot(1)
                .with_ty(Type::Bool),
            {
                let mut l = Op::simple("LambdaRegion", vec![0], vec![2, 2]).with_ty(f_bool.clone());
                l.branches = vec![Region {
                    params: vec![
                        Slot {
                            name: "n".to_string(),
                            ty: Type::Nat,
                            shape: vec![-1],
                        },
                        Slot {
                            name: "b".to_string(),
                            ty: Type::Bool,
                            shape: vec![2],
                        },
                    ],
                    plan: vec![
                        Op::simple("Param", vec![], vec![-1])
                            .with_slot(0)
                            .with_ty(Type::Nat),
                        Op::simple("Param", vec![], vec![2])
                            .with_slot(1)
                            .with_ty(Type::Bool),
                        {
                            let mut u =
                                Op::simple("Unfold", vec![0, 1], vec![2]).with_ty(Type::Bool);
                            u.branches = vec![Region {
                                params: vec![Slot {
                                    name: "s".to_string(),
                                    ty: Type::Bool,
                                    shape: vec![2],
                                }],
                                plan: vec![Op::simple("Param", vec![], vec![2])
                                    .with_slot(0)
                                    .with_ty(Type::Bool)],
                                result: 0,
                            }];
                            u
                        },
                    ],
                    result: 2,
                }];
                l
            },
            Op::simple("Einsum", vec![2, 1], vec![2])
                .with_spec("...ij,...j->...i")
                .with_ty(Type::Bool),
            Op::simple("Output", vec![3], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&lam_layout).unwrap();
    let mut bad = lam_layout.clone();
    bad.plan[2].branches.clear();
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = lam_layout.clone();
    bad.plan[2].branches[0].params.pop();
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = lam_layout.clone();
    bad.plan[2].branches[0].params[1].ty = Type::Nat;
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = lam_layout.clone();
    bad.plan[2].shape = vec![2, 1];
    assert!(verify_lir_unsealed(&bad).is_err());

    // Typed Einsum must use ...ij,...j->...i
    let mut bad_ein = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "f".to_string(),
                ty: f_bool.clone(),
                shape: vec![2, 2],
            },
            Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2, 2])
                .with_slot(0)
                .with_ty(f_bool),
            Op::simple("Input", vec![], vec![2])
                .with_slot(1)
                .with_ty(Type::Bool),
            Op::simple("Einsum", vec![0, 1], vec![2])
                .with_spec("...ij,...j->...i")
                .with_ty(Type::Bool),
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&bad_ein).unwrap();
    bad_ein.plan[2].spec = "...ji,...j->...i".to_string();
    assert!(verify_lir_unsealed(&bad_ein).is_err());
}

#[test]
fn lir_opt_folding_paths() {
    // Closed parity(10) folds through cyclic powers buffer (k >= p0).
    let closed_parity = compile_checked(
        "def f : Bool = iter 10 { zero => false; succ b => if b then false else true }",
    );
    let cp = make_layout(&closed_parity, &LayoutConfig::default()).unwrap();
    verify_lir(&cp).unwrap();

    // Closed add(3, 5) exercises Shift/Add folding in finish_inner.
    let closed_add = compile_checked(
        "def f : Nat = (fun a: Nat. fun b: Nat. iter a { zero => b; succ x => succ x }) 3 5",
    );
    let ca = make_layout(&closed_add, &LayoutConfig::default()).unwrap();
    verify_lir(&ca).unwrap();

    // Open parity with tiny powers budget strips powers buffer via fit_powers.
    let open_parity = compile_checked(
        "def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ b => if b then false else true }",
    );
    let raw = lower_raw(&open_parity, 1 << 20, 1 << 16, 4096).unwrap();
    let stripped = finish(raw, 4096, 1, 1 << 16).unwrap();
    verify_lir(&stripped).unwrap();
    assert!(stripped
        .buffers
        .iter()
        .all(|b| !b.name.starts_with("powers_")));

    // Closed IfRegion selecting constant Nat branch.
    let closed_if = compile_checked("def f : Bool -> Nat = fun c: Bool. if c then 2 else 5");
    let ci = make_layout(&closed_if, &LayoutConfig::default()).unwrap();
    verify_lir(&ci).unwrap();

    // Hole inside LambdaRegion with Nat capture.
    let hole_lam = compile_checked(
        "extern h : Bool -> Bool\ndef f : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. iter n { zero => h x; succ b => if b then false else true }",
    );
    let hl = make_layout(&hole_lam, &LayoutConfig::default()).unwrap();
    verify_lir(&hl).unwrap();

    // with_powers when budget.ops is tiny returns original op on R0405.
    let mut bud = Budget::new(&open_parity, 1 << 20, 1, SmallSet::new(), 4096).unwrap();
    let raw_op = Op::simple("Unfold", vec![], vec![2]).with_ty(Type::Bool);
    let res = with_powers(raw_op.clone(), &open_parity, open_parity.root, &mut bud).unwrap();
    assert_eq!(res, raw_op);
}

#[test]
fn normalize_and_verify_context_splits() {
    // Interleaved binder ids in If exact split: b0 in branch, b1 in cond, b2 in branch.
    let src_inter = "def f : Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. if b then (if a then c else c) else (if c then a else a)";
    let tp_inter = compile_checked(src_inter);
    verify_tir(&tp_inter).unwrap();
    let norm_inter = normalize(&tp_inter, 1 << 16, 1 << 20).unwrap();
    verify_tir(&norm_inter).unwrap();
    let lay_inter = make_layout(&norm_inter, &LayoutConfig::default()).unwrap();
    verify_lir(&lay_inter).unwrap();

    // Same binder order reversed (a in cond, b/c in branches) and exact split violation.
    let src_rev = "def f : Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. if a then (if b then c else c) else (if c then b else b)";
    let mut tp_rev = compile_checked(src_rev);
    let root = tp_rev.root.0 as usize;
    let b_lam = tp_rev.nodes[root].children[0].0 as usize;
    let c_lam = tp_rev.nodes[b_lam].children[0].0 as usize;
    let if_node = tp_rev.nodes[c_lam].children[0].0 as usize;
    let bad_ctx = tp_rev.contexts.intern(vec![0, 2]);
    tp_rev.nodes[if_node].ctx = bad_ctx;
    assert!(verify_tir(&tp_rev).is_err());

    // Iter step/base mismatch on context.
    let mut tp_it = compile_checked("def f : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. iter n { zero => x; succ b => if b then false else true }");
    let r = tp_it.root.0 as usize;
    let x_lam = tp_it.nodes[r].children[0].0 as usize;
    let it = tp_it.nodes[x_lam].children[0].0 as usize;
    let step = tp_it.nodes[it].children[2].0 as usize;
    let bad_step_ctx = tp_it.contexts.intern(vec![1]);
    tp_it.nodes[step].ctx = bad_step_ctx;
    assert!(verify_tir(&tp_it).is_err());
}

#[test]
fn lower_higher_order_nat_and_bool_paths() {
    let progs = [
        "def p : (Bool -> Bool) -> Bool = fun f: Bool -> Bool. f (f true)",
        "def p : (Bool -> Bool -> Bool) -> Bool = fun f: Bool -> Bool -> Bool. f true false",
        "def p : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. (fun g: Bool -> Bool. g b) (fun x: Bool. if a then x else (if x then false else true))",
        "def p : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. iter n { zero => x; succ b => if b then false else true }",
        "def p : Nat -> Nat = fun n: Nat. iter n { zero => 2; succ y => succ (succ y) }",
        "def p : Bool -> (Bool -> Bool) = fun a: Bool. fun b: Bool. if a then b else (if b then false else true)",
        "def p : ((Bool -> Bool) -> Bool) -> Bool = fun k: (Bool -> Bool) -> Bool. k (fun x: Bool. if x then false else true)",
        "def p : Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. if (if a then true else false) then (if b then c else (if c then false else true)) else (if c then b else (if b then false else true))",
        "def p : Nat -> Nat -> Bool = fun n: Nat. fun m: Nat. iter (iter n { zero => m; succ z => succ z }) { zero => true; succ b => if b then false else true }",
    ];
    let cfg = LayoutConfig::default();
    for src in progs {
        let parsed = parse(src, "ho.rum").unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
        let checked = check(&parsed);
        if let Ok(tp) = checked {
            verify_tir(&tp).unwrap();
            let norm = normalize(&tp, cfg.max_plan_ops, cfg.max_dense_elems).unwrap();
            verify_tir(&norm).unwrap();
            let lay = make_layout(&norm, &cfg).unwrap_or_else(|e| panic!("layout: {e:?}\n{src}"));
            verify_lir(&lay).unwrap_or_else(|e| panic!("verify_lir: {e:?}\n{src}"));
            let wire = encode_layout(&lay);
            assert_eq!(encoded_layout_len(&lay), wire.len());
            assert_eq!(decode_layout(&wire).unwrap(), lay);
        }
    }
}

#[test]
fn smallset_collect_and_extend_unordered() {
    let mut set: SmallSet<u32> = [2, 1, 3, 1].into_iter().collect();
    assert!((1..=3).all(|key| set.contains(&key)));
    assert!(!set.contains(&4));
    set.extend([5, 4, 2, 5]);
    assert!((1..=5).all(|key| set.contains(&key)));
    assert!(!set.contains(&6));
}
