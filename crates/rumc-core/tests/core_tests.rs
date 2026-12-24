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
