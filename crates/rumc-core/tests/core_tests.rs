use rumc::{
    canonical, check, check_source, decode_layout, encode_layout, layout_hash, make_layout,
    make_layout_core, multilinear_slots, normalize, parse, pretty_program, tir_kinds, verify_lir,
    verify_lir_unsealed, verify_tir, LayoutConfig, Type, RUM_IR_VERSION,
};
use std::fs;
use std::path::Path;

#[test]
fn examples_parse_check_lower_and_hash_deterministically() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut count = 0;
    for entry in fs::read_dir(&dir).expect("read examples") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("rum") {
            continue;
        }
        let src = fs::read_to_string(&path).expect("read rum file");
        let name = path.to_string_lossy().to_string();
        let ast = parse(&src, &name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let printed = pretty_program(&ast);
        let reparsed = parse(&printed, &name).unwrap_or_else(|e| panic!("{name} reparse: {e}"));
        assert_eq!(ast, reparsed, "round-trip failed for {name}");

        let typed = check(&ast).unwrap_or_else(|e| panic!("{name} check: {e}"));
        verify_tir(&typed).unwrap_or_else(|e| panic!("{name} verify_tir: {e}"));

        let cfg = LayoutConfig::default();
        let l1 = make_layout(&typed, &cfg).unwrap_or_else(|e| panic!("{name} layout 1: {e}"));
        let l2 = make_layout(&typed, &cfg).unwrap_or_else(|e| panic!("{name} layout 2: {e}"));
        let core =
            make_layout_core(&typed, &cfg).unwrap_or_else(|e| panic!("{name} layout core: {e}"));
        verify_lir_unsealed(&core).unwrap_or_else(|e| panic!("{name} verify_lir_unsealed: {e}"));
        verify_lir(&l1).unwrap_or_else(|e| panic!("{name} verify_lir: {e}"));
        assert_eq!(l1.version, RUM_IR_VERSION);
        assert_eq!(canonical(&l1).unwrap(), canonical(&l2).unwrap());
        assert_eq!(l1.hash, l2.hash);
        assert_eq!(l1.hash, layout_hash(&l1).unwrap());
        let wire = encode_layout(&l1);
        let decoded = decode_layout(&wire).unwrap_or_else(|e| panic!("{name} decode_layout: {e}"));
        assert_eq!(decoded, l1, "wire round-trip mismatch for {name}");
        assert!(canonical(&l1)
            .unwrap()
            .starts_with(&RUM_IR_VERSION.to_le_bytes()));
        count += 1;
    }
    assert!(count >= 8, "expected at least 8 example programs");
}

#[test]
fn error_codes_and_precedence() {
    let cases = [
        ("def x : Bool = )", "R0001"),
        ("def x : Bool = (true", "R0002"),
        ("def x : Bool = 4294967296", "R0003"),
        ("def x : Bool = 31abc", "R0004"),
        ("def x : Bool = xyz", "R0101"),
        (
            "def x : Bool -> Bool = fun y:Bool. (fun y:Bool. true) y",
            "R0102",
        ),
        (
            "extern h:Bool->Bool extern h:Bool->Bool def t:Bool=true",
            "R0103",
        ),
        ("extern h:Bool->Bool def f:Bool->Bool=fun h:Bool.h", "R0104"),
        ("def x : Bool -> Bool = fun y:Bool. y y", "R0201"),
        ("def x : Bool -> Bool = fun y:Bool. true", "R0202"),
        ("def x : Bool -> Bool = true", "R0203"),
        ("def x : Bool = true false", "R0204"),
        (
            "def x : Bool -> Bool = fun y:Bool. if true then y else false",
            "R0205",
        ),
        (
            "def x : Bool -> Bool = fun y:Bool. if y then y else false",
            "R0201",
        ),
        (
            "def x : Bool -> Bool = fun y:Bool. if y then false else y",
            "R0201",
        ),
        ("def x : Bool = if zero then true else false", "R0206"),
        ("def x : Nat = iter true {zero=>0;succ y=>y}", "R0207"),
        (
            "def f : Nat -> Nat = fun b:Nat. iter 0 {zero=>1;succ y=>b}",
            "R0208",
        ),
        (
            "def f : Nat = iter 3 {zero=>true;succ y=>if y then 1 else 2}",
            "R0209",
        ),
        ("def f : Vec[12x] = true", "R0004"),
        ("def f : Nat = 005\u{0665}", "R0004"),
        ("def f : Nat = \u{00b2}", "R0004"),
        ("def f : Nat = \u{096b}", "R0004"),
    ];
    for (src, code) in cases {
        let err = check_source(src, "test.rum").expect_err(src);
        assert_eq!(err.code(), code, "source: {src}, err: {err}");
        assert!(!err.hint().is_empty(), "missing hint for {src}");
    }
}

#[test]
fn tir_kinds_registry_complete() {
    assert_eq!(
        tir_kinds(),
        vec![
            "True", "False", "Var", "Extern", "Fun", "App", "If", "Numeral", "Zero", "Succ", "Iter"
        ]
    );
}

#[test]
fn normalize_and_multilinear_slots_work() {
    let p = check_source(
        "extern h:Bool->Bool def f:Bool->Bool->Bool=fun b:Bool. fun x:Bool. if h b then x else x",
        "t.rum",
    )
    .unwrap();
    let n = normalize(&p, 1 << 20, 1 << 24).unwrap();
    verify_tir(&n).unwrap();
    assert_eq!(multilinear_slots(&p).unwrap(), vec![1]);
    assert_eq!(multilinear_slots(&n).unwrap(), vec![1]);
}

#[test]
fn dim_checked_overflow() {
    let mut ty = Type::Bool;
    for _ in 0..62 {
        ty = Type::fun(Type::Bool, ty);
    }
    assert_eq!(ty.dim().unwrap(), 1u64 << 63);
    let err = Type::fun(Type::Bool, ty).dim().unwrap_err();
    assert_eq!(err.code(), "R0401");
    assert_eq!(Type::Nat.dim().unwrap_err().code(), "R0403");
}

#[test]
fn deep_nesting_no_stack_overflow() {
    let depth = 2500;
    let src = format!(
        "def x : {}Bool{} = {}false{}",
        "(".repeat(depth),
        ")".repeat(depth),
        "(".repeat(depth),
        ")".repeat(depth)
    );
    let p = check_source(&src, "deep.rum").unwrap();
    verify_tir(&p).unwrap();
}

#[test]
fn alpha_equiv_layout_hashes_match() {
    let a = make_layout(
        &check_source("def id : Bool -> Bool = fun x: Bool. x", "a.rum").unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    let b = make_layout(
        &check_source("def other : Bool -> Bool = fun y: Bool. y", "b.rum").unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    assert_eq!(a.hash, b.hash);
}

#[test]
fn bool_basis_indices_distinct() {
    let t = make_layout(
        &check_source("def t : Bool = true", "t.rum").unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    let f = make_layout(
        &check_source("def f : Bool = false", "f.rum").unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    assert_eq!(t.buffers[0].entries, vec![(0, 1)]);
    assert_eq!(f.buffers[0].entries, vec![(1, 1)]);
    let it = make_layout(
        &check_source(
            "def p : Bool -> Bool = fun x: Bool. if x then true else false",
            "p.rum",
        )
        .unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    let branch_entries: Vec<Vec<(u64, u64)>> = it
        .plan
        .iter()
        .flat_map(|op| op.branches.iter())
        .flat_map(|reg| reg.plan.iter())
        .filter_map(|op| {
            if op.tag == "Basis" {
                Some(vec![(op.index as u64, 1)])
            } else if op.tag == "ConstTensor" {
                it.buffers
                    .iter()
                    .find(|b| b.name == op.buf)
                    .map(|b| b.entries.clone())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(branch_entries, vec![vec![(0, 1)], vec![(1, 1)]]);
}

#[test]
fn deep_type_equality_and_mismatch() {
    let mut a = Type::Bool;
    let mut b = Type::Bool;
    let mut c = Type::Nat;
    for _ in 0..1000 {
        a = Type::fun(Type::Bool, a);
        b = Type::fun(Type::Bool, b);
        c = Type::fun(Type::Bool, c);
    }
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_ne!(
        Type::fun(Type::Bool, Type::Nat),
        Type::fun(Type::Nat, Type::Bool)
    );
    assert_ne!(
        Type::fun(Type::Bool, Type::Bool),
        Type::fun(Type::Bool, Type::Nat)
    );
}

#[test]
fn disjoint_branch_contexts_rejected() {
    let err = check_source(
        "def f : Bool -> Bool -> Bool -> Bool = fun c: Bool. fun x: Bool. fun y: Bool. if c then x else y",
        "d.rum",
    )
    .unwrap_err();
    assert_eq!(err.code(), "R0205");
}

#[test]
fn if_merged_leftovers_rejected() {
    let err = check_source(
        "def f : Bool -> Bool -> Bool = fun c: Bool. fun x: Bool. if c then x else false",
        "m.rum",
    )
    .unwrap_err();
    assert_eq!(err.code(), "R0205");
}

#[test]
fn iter_hole_state_origin_exempt() {
    let p = check_source(
        "extern h: Nat -> Nat def f : Nat -> Nat = fun s: Nat. iter 2 {zero => s; succ y => h y}",
        "o.rum",
    )
    .unwrap();
    assert!(multilinear_slots(&p).unwrap().is_empty());
}

#[test]
fn hole_iter_not_folded() {
    for term in [
        "iter 0 {zero => true; succ y => h y}",
        "iter 1 {zero => true; succ y => if y then true else h true}",
    ] {
        let src = format!("extern h: Bool -> Bool def f : Bool = {term}");
        let prog = check_source(&src, "hf.rum").unwrap();
        let l = make_layout(&prog, &LayoutConfig::default()).unwrap();
        assert!(
            l.plan.iter().any(|op| op.tag == "Unfold"),
            "hole-driven iter must stay as Unfold op for {term}"
        );
    }
}

#[test]
fn layout_hash_covers_buffer_entries() {
    let l = make_layout(
        &check_source("def t : Bool = true", "t.rum").unwrap(),
        &LayoutConfig::default(),
    )
    .unwrap();
    let mut mutated = l.clone();
    mutated.buffers[0].entries = vec![(1, 1)];
    assert_ne!(layout_hash(&l).unwrap(), layout_hash(&mutated).unwrap());
}

#[test]
fn layout_wire_roundtrip_nested_regions() {
    let prog = check_source(
        "extern h: Bool -> Bool def f : Bool -> Bool -> Bool = fun c: Bool. fun x: Bool. if h c then x else x",
        "nr.rum",
    )
    .unwrap();
    let l = make_layout(&prog, &LayoutConfig::default()).unwrap();
    let wire = encode_layout(&l);
    let back = decode_layout(&wire).unwrap();
    assert_eq!(back, l);
    let mut truncated = wire.clone();
    truncated.pop();
    assert!(decode_layout(&truncated).is_err());
    let mut trailing = wire;
    trailing.push(0);
    assert!(decode_layout(&trailing).is_err());
}

#[test]
fn layout_wire_truncated_counts() {
    use rumc::lir::{Layout, Op, Region, Slot};

    let mut layout = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".into(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    let reject_count = |wire: Vec<u8>| {
        // The final count precedes empty holes, empty hash, and absent Nat support.
        let mut truncated = wire[..wire.len() - 13].to_vec();
        truncated.extend_from_slice(&10_000u32.to_le_bytes());
        let err = decode_layout(&truncated).unwrap_err();
        assert_eq!(err.code(), "IE0001");
        assert_eq!(err.message(), "truncated layout wire");
    };

    reject_count(encode_layout(&layout)); // root op count
    layout.plan.push(Op::simple("Output", vec![], vec![]));
    reject_count(encode_layout(&layout)); // branch count
    layout.plan[0].branches.push(Region {
        params: vec![],
        result: 0,
        plan: vec![],
    });
    reject_count(encode_layout(&layout)); // region op count
}

#[test]
fn r0401_names_type_and_product() {
    let mut ty = Type::Bool;
    for _ in 0..62 {
        ty = Type::fun(Type::Bool, ty);
    }
    let over = Type::fun(Type::Bool, ty);
    let err = over.dim().unwrap_err();
    assert_eq!(err.code(), "R0401");
    let msg = err.message();
    assert!(msg.contains("Bool"), "R0401 missing type name: {msg}");
    assert!(
        msg.contains("18446744073709551616"),
        "R0401 missing exact product: {msg}"
    );
    assert!(!err.hint().is_empty());

    let shape_err = rumc::checked_prod_u64(&[1i64 << 40, 1i64 << 30]).unwrap_err();
    assert_eq!(shape_err.code(), "R0401");
    assert!(
        shape_err.message().contains("1180591620717411303424"),
        "checked_prod_u64 missing product: {}",
        shape_err.message()
    );
}

#[test]
fn r0402_names_budget_largest_buffer_and_type() {
    let cfg = LayoutConfig {
        max_dense_elems: 2,
        max_nat_support: 4096,
        max_plan_ops: 1 << 20,
        slack: 0,
    };
    let prog_large = check_source(
        "extern h : Vec[4] -> Vec[4] def g : Bool -> Vec[4] -> Vec[4] = fun b:Bool. fun x:Vec[4]. if b then x else h x",
        "budget2.rum",
    )
    .unwrap();
    let err = make_layout(&prog_large, &cfg).unwrap_err();
    assert_eq!(err.code(), "R0402");
    let msg = err.message();
    assert!(msg.contains("elements"), "missing elements: {msg}");
    assert!(msg.contains("budget 2"), "missing budget: {msg}");
    assert!(
        msg.contains("largest buffer"),
        "missing largest buffer: {msg}"
    );
    assert!(msg.contains("type"), "missing type: {msg}");
    assert!(!err.hint().is_empty(), "missing hint");

    let pure_bool = check_source(
        "def b : (Bool -> Bool -> Bool) -> Bool = fun f: Bool -> Bool -> Bool. f true false",
        "bool_budget.rum",
    )
    .unwrap();
    let berr = make_layout(&pure_bool, &cfg).unwrap_err();
    assert_eq!(berr.code(), "R0402");
    let bmsg = berr.message();
    assert!(bmsg.contains("needs"), "missing needs: {bmsg}");
    assert!(bmsg.contains("budget 2"), "missing budget: {bmsg}");
    assert!(
        bmsg.contains("largest buffer"),
        "missing largest buffer: {bmsg}"
    );
    assert!(bmsg.contains("type"), "missing type: {bmsg}");
    assert!(!berr.hint().is_empty(), "missing hint");
}

#[test]
fn einsum_fusion_limit_enforced() {
    let mut ty_str = String::from("Bool");
    for _ in 0..10 {
        ty_str = format!("Bool -> {ty_str}");
    }
    let src = format!(
        "def wide : ({ty_str}) -> Bool = fun f: ({ty_str}). f true true true true true true true true true true"
    );
    let prog = check_source(&src, "wide.rum").unwrap();
    let cfg = LayoutConfig {
        max_dense_elems: 64,
        max_nat_support: 4096,
        max_plan_ops: 1 << 20,
        slack: 0,
    };
    let err = make_layout(&prog, &cfg).unwrap_err();
    assert_eq!(err.code(), "R0402");
    assert!(err.message().contains("budget 64"), "{}", err.message());
    assert!(
        err.message().contains("largest buffer"),
        "{}",
        err.message()
    );
    assert!(err.message().contains("type"), "{}", err.message());

    let mut huge_ty = String::from("Bool");
    for _ in 0..53 {
        huge_ty = format!("Bool -> {huge_ty}");
    }
    let args = vec!["true"; 53].join(" ");
    let huge_src =
        format!("def too_many_labels : ({huge_ty}) -> Bool = fun f: ({huge_ty}). f {args}");
    let huge_prog = check_source(&huge_src, "labels.rum").unwrap();
    let herr = make_layout(&huge_prog, &LayoutConfig::default()).unwrap_err();
    assert_eq!(herr.code(), "R0402");
    assert!(herr.message().contains("elements"), "{}", herr.message());
    assert!(
        herr.message().contains("largest buffer"),
        "{}",
        herr.message()
    );
    assert!(herr.message().contains("type"), "{}", herr.message());
    assert!(!herr.hint().is_empty());
}

#[test]
fn captured_pending_budget_enforced() {
    let cfg = LayoutConfig {
        max_dense_elems: 1 << 24,
        max_nat_support: 4096,
        max_plan_ops: 200,
        slack: 0,
    };
    let src_cap = "def cap : ((Bool -> Bool) -> Vec[64] -> Vec[64] -> Bool) -> Bool -> Vec[64] -> Vec[64] -> Bool = fun f: (Bool -> Bool) -> Vec[64] -> Vec[64] -> Bool. fun b: Bool. fun y: Vec[64]. fun z: Vec[64]. f (if b then (fun p: Bool. p) else (fun q: Bool. if q then false else true)) y z";
    let prog_cap = check_source(src_cap, "cap_pending.rum").unwrap();
    let err_cap = make_layout(&prog_cap, &cfg).unwrap_err();
    assert_eq!(
        err_cap.code(),
        "R0405",
        "expected R0405 for pending_dims combinations: {err_cap}"
    );
}

#[test]
fn layout_helpers_and_slack_rejected() {
    assert_eq!(rumc::layout::identity_plan_args(), [0]);
    assert!(rumc::layout::args_topo_ordered(1, &[0]));
    assert!(!rumc::layout::args_topo_ordered(1, &[1]));
    assert!(!rumc::layout::args_topo_ordered(1, &[-1]));
    assert!(!rumc::layout::args_topo_ordered(0, &[0]));
    let plan = rumc::layout::build_identity_plan(&[4]);
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[0].tag, "Input");
    assert_eq!(plan[0].slot, 0);
    assert_eq!(plan[1].tag, "Output");
    assert_eq!(plan[1].args, vec![0]);

    let p = check_source("def f : Bool = true", "s.rum").unwrap();
    let cfg = LayoutConfig {
        slack: 1,
        ..LayoutConfig::default()
    };
    let err = make_layout(&p, &cfg).unwrap_err();
    assert_eq!(err.code(), "R0501");
}

#[test]
fn tir_kind_and_json_roundtrip() {
    for &name in &[
        "True", "False", "Var", "Extern", "Fun", "App", "If", "Numeral", "Zero", "Succ", "Iter",
    ] {
        let kind = rumc::TirKind::parse(name).expect("valid TirKind");
        assert_eq!(kind.as_str(), name);
    }
    assert!(rumc::TirKind::parse("Unknown").is_none());
    let p = check_source("def t : Bool = true", "j.rum").unwrap();
    let j = p.to_json().unwrap();
    assert!(j.contains("True"));
    assert!(j.contains("Bool"));
}

#[test]
fn diag_and_span_accessors() {
    let sp = rumc::Span::new("a.rum", 3, 9);
    assert_eq!(sp.to_string(), "a.rum:3..9");
    let rel = rumc::Span::new("a.rum", 0, 1);
    let err = rumc::RumError::diagnostic_with_related(
        "R0102",
        "shadowed",
        sp.clone(),
        "rename",
        vec![rel.clone()],
    );
    assert_eq!(err.code(), "R0102");
    assert_eq!(err.span(), Some(&sp));
    assert_eq!(err.hint(), "rename");
    assert_eq!(err.related(), &[rel]);
    assert!(!err.is_ir_violation());
    assert_eq!(err.violation_node_id(), None);
    let formatted = err.to_string();
    assert!(formatted.contains("R0102"));
    assert!(formatted.contains("a.rum:3..9"));
    assert!(formatted.contains("related:"));
    assert!(formatted.contains("hint: rename"));

    let ir = rumc::RumError::ir_violation(7, sp, "bad node");
    assert!(ir.is_ir_violation());
    assert_eq!(ir.violation_node_id(), Some(7));
    assert_eq!(ir.code(), "IE0001");
}

#[test]
fn type_helpers_and_dim_expr_checks() {
    assert_eq!(Type::Bool.kind(), "Bool");
    assert_eq!(Type::Nat.kind(), "Nat");
    assert_eq!(Type::Vec(3).kind(), "Vec");
    assert_eq!(Type::fun(Type::Bool, Type::Nat).kind(), "Fun");
    assert!(Type::Bool.is_bool());
    assert!(!Type::Nat.is_bool());
    assert!(Type::Nat.is_nat());
    assert!(!Type::Bool.is_nat());
    assert!(Type::fun(Type::Bool, Type::Bool).is_fun());
    assert!(!Type::Bool.is_fun());

    assert_eq!(Type::Bool.dim_u128_checked().unwrap(), 2);
    assert_eq!(Type::Vec(5).dim_u128_checked().unwrap(), 5);
    assert!(!Type::Vec(4).too_large(4));
    assert!(Type::Vec(5).too_large(4));
    assert!(Type::Nat.too_large(100));
    assert!(!Type::fun(Type::Bool, Type::Vec(3)).too_large(6));
    assert!(Type::fun(Type::Bool, Type::Vec(3)).too_large(5));

    assert_eq!(rumc::numel(&[2, 3, 4]).unwrap(), 24);
    assert!(rumc::numel(&[-1, 2]).is_err());

    let e_bool = rumc::dim_expr(&Type::Bool, None).unwrap();
    assert_eq!(rumc::eval_dim(&e_bool, &[]).unwrap(), 2);
    let e_nat = rumc::dim_expr(&Type::Nat, Some(0)).unwrap();
    assert_eq!(rumc::eval_dim(&e_nat, &[7]).unwrap(), 7);
    assert_eq!(rumc::eval_dim(&e_nat, &[]).unwrap_err().code(), "R0404");
    assert_eq!(
        rumc::dim_expr(&Type::Nat, None).unwrap_err().code(),
        "R0403"
    );
    let e_max = rumc::DimExpr::Max(rumc::DimAtom::Fixed(3), rumc::DimAtom::SlotLen(0));
    assert_eq!(rumc::eval_dim(&e_max, &[5]).unwrap(), 5);
    assert_eq!(rumc::eval_dim(&e_max, &[1]).unwrap(), 3);
    let e_sum = rumc::DimExpr::Sum(rumc::DimAtom::Fixed(2), rumc::DimAtom::Fixed(4));
    assert_eq!(rumc::eval_dim(&e_sum, &[]).unwrap(), 6);
    assert_eq!(
        rumc::eval_dim(
            &rumc::DimExpr::Sum(rumc::DimAtom::Fixed(u64::MAX), rumc::DimAtom::Fixed(1)),
            &[]
        )
        .unwrap_err()
        .code(),
        "R0401"
    );
    assert_eq!(Type::Nat.shape().unwrap(), vec![-1]);
    assert_eq!(
        Type::fun(Type::Vec(3), Type::Bool).shape().unwrap(),
        vec![2, 3]
    );
}

#[test]
fn lexer_helpers_and_rejections() {
    assert!(rumc::lexer::is_all_ascii(b"abc_123"));
    assert!(!rumc::lexer::is_all_ascii("abc\u{00e9}".as_bytes()));
    assert_eq!(rumc::lexer::parse_u32_ascii("0"), Some(0));
    assert_eq!(rumc::lexer::parse_u32_ascii("4294967295"), Some(u32::MAX));
    assert_eq!(rumc::lexer::parse_u32_ascii("4294967296"), None);
    assert_eq!(rumc::lexer::parse_u32_ascii("12a"), None);
    assert_eq!(rumc::lexer::parse_u32_ascii(""), None);
    assert_eq!(rumc::lexer::parse_u64_ascii("0"), Some(0));
    assert_eq!(
        rumc::lexer::parse_u64_ascii("18446744073709551615"),
        Some(u64::MAX)
    );
    assert_eq!(rumc::lexer::parse_u64_ascii("18446744073709551616"), None);
    assert_eq!(rumc::lexer::parse_u64_ascii("9x"), None);
    assert_eq!(rumc::lexer::parse_u64_ascii(""), None);
}

#[test]
fn ast_inequality_checks() {
    let a = parse("def f : Bool = true", "a.rum").unwrap();
    let b = parse("def f : Bool = false", "a.rum").unwrap();
    let c = parse("def g : Bool = true", "a.rum").unwrap();
    let d = parse("extern h : Bool -> Bool def f : Bool = true", "a.rum").unwrap();
    let e = parse("extern h : Nat -> Nat def f : Bool = true", "a.rum").unwrap();
    assert_ne!(a, b);
    assert_ne!(a, c);
    assert_ne!(a, d);
    assert_ne!(d, e);
    assert_eq!(a, a.clone());
}

#[test]
fn lir_verify_and_wire_reject_corruption() {
    let p = check_source("def f : Bool -> Bool = fun x: Bool. x", "v.rum").unwrap();
    let lay = make_layout(&p, &LayoutConfig::default()).unwrap();
    let printed = rumc::show(&lay);
    assert!(printed.contains("rumc ir"));
    assert!(printed.contains(&lay.hash));

    let mut bad_hash = lay.clone();
    bad_hash.hash = "0".repeat(64);
    assert!(verify_lir(&bad_hash).is_err());

    let mut bad_ver = lay.clone();
    bad_ver.version = 99;
    assert!(verify_lir_unsealed(&bad_ver).is_err());

    let mut bad_arg = lay.clone();
    bad_arg.plan[1].args = vec![1];
    assert!(verify_lir_unsealed(&bad_arg).is_err());

    let wire = encode_layout(&lay);
    assert!(decode_layout(&wire[..wire.len() - 1]).is_err());
    assert!(decode_layout(&[]).is_err());
    let mut flipped = wire.clone();
    flipped[0] ^= 0xFF;
    let corrupt_ok = decode_layout(&flipped).and_then(|d| {
        verify_lir(&d)?;
        Ok(d)
    });
    assert!(corrupt_ok.is_err());
}

#[test]
fn nat_power_folding_and_lower_raw_paths() {
    let parity = check_source(
        "def p : Bool = (fun n: Nat. iter n { zero => false ; succ bit => if bit then false else true }) 10",
        "p.rum",
    )
    .unwrap();
    let raw = rumc::lower_raw(&parity, 1 << 24, 1 << 20, 4096).unwrap();
    let finished = rumc::finish(raw, 4096, 1 << 24, 1 << 20).unwrap();
    verify_lir(&finished).unwrap();
    assert!(!finished.buffers.is_empty());

    let add = check_source(
        "def a : Nat = (fun n: Nat. fun m: Nat. iter n { zero => m ; succ t => succ t }) 5 7",
        "a.rum",
    )
    .unwrap();
    let add_lay = make_layout(&add, &LayoutConfig::default()).unwrap();
    assert_eq!(add_lay.nat_output_support, Some(13));
    verify_lir(&add_lay).unwrap();

    let ext = check_source(
        "extern h : Vec[4] -> Vec[4] def f : Bool -> Vec[4] -> Vec[4] = fun b: Bool. fun x: Vec[4]. if b then x else h x",
        "ext.rum",
    )
    .unwrap();
    let exposed = rumc::expose_inputs(&ext).unwrap();
    verify_tir(&exposed).unwrap();
    let ext_lay = make_layout(&ext, &LayoutConfig::default()).unwrap();
    verify_lir(&ext_lay).unwrap();
    assert_eq!(ext_lay.holes.len(), 1);
    assert_eq!(ext_lay.holes[0].name, "h");
}

#[test]
fn verify_tir_rejects_malformed_and_fragment_checks() {
    let mut p = check_source("def f : Bool = true", "m.rum").unwrap();
    let empty: std::collections::BTreeMap<u32, (String, Type)> = std::collections::BTreeMap::new();
    let root_ty = p.root_ty().unwrap().clone();
    assert!(rumc::verify_tir_fragment(&p, p.root, &root_ty, &[], &empty).is_ok());
    p.root = rumc::NodeId(999);
    assert!(verify_tir(&p).is_err());

    let ext = check_source(
        "extern h : Bool -> Bool def f : Bool -> Bool = fun x: Bool. h x",
        "fr.rum",
    )
    .unwrap();
    verify_tir(&ext).unwrap();
    let ext_ty = ext.root_ty().unwrap().clone();
    assert!(rumc::verify_tir_fragment(&ext, ext.root, &ext_ty, &[], &empty).is_ok());
    assert!(rumc::verify_tir_fragment(&ext, ext.root, &Type::Nat, &[], &empty).is_err());
}

#[test]
fn overlap_check_reports_earliest_span() {
    let err = check_source(
        "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then (if b then a else b) else a",
        "ov.rum",
    )
    .unwrap_err();
    assert_eq!(err.code(), "R0201");
}
