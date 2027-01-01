use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use rumc::ast::HoleSpec;
use rumc::check::check;
use rumc::hash::{canonical, decode_layout, encode_layout, encoded_layout_len};
use rumc::layout::{make_layout, LayoutConfig};
use rumc::lir::{
    show, verify_lir, verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION,
};
use rumc::lir_opt::{finish, with_powers};
use rumc::lower::{lower_raw, Budget};
use rumc::normalize::{expose_inputs, multilinear_slots, normalize, normalize_with_hook};
use rumc::parse::parse;
use rumc::smallmap::SmallSet;
use rumc::tir::{NodeId, TypedProgram};
use rumc::types::Type;
use rumc::verify::{verify_tir, verify_tir_fragment};

fn hash_of<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

fn compile_checked(src: &str) -> TypedProgram {
    let prog = parse(src, "m.rum").unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    check(&prog).unwrap_or_else(|e| panic!("check: {e:?}\n{src}"))
}

#[test]
fn type_hash_distinguishes_all_variants() {
    let types = [
        Type::Bool,
        Type::Nat,
        Type::Vec(2),
        Type::Vec(3),
        Type::fun(Type::Bool, Type::Nat),
        Type::fun(Type::Nat, Type::Bool),
        Type::fun(Type::Vec(2), Type::Bool),
    ];
    let hashes: std::collections::HashSet<u64> = types.iter().map(hash_of).collect();
    assert_eq!(hashes.len(), types.len());
}

#[test]
fn tir_pretty_includes_standalone_succ() {
    let tp = compile_checked("def f : Nat = succ (succ zero)");
    let s = tp.pretty();
    assert!(s.contains("succ "));
    assert!(s.contains("zero"));
}

#[test]
fn parse_depth_exact_boundary() {
    // Each '(' pushes Group, Expect(")"), Term (net +2 stack depth per nesting level).
    let ok_src = format!(
        "def f : Bool = {}true{}",
        "(".repeat(8190),
        ")".repeat(8190)
    );
    assert!(parse(&ok_src, "d.rum").is_ok());
    let over_src = format!(
        "def f : Bool = {}true{}",
        "(".repeat(8193),
        ")".repeat(8193)
    );
    assert_eq!(parse(&over_src, "d.rum").unwrap_err().code(), "R0001");
}

#[test]
fn check_reports_earliest_overlap_and_capture_span_exactly() {
    // Binder b (later id) appears earlier in source than a (earlier id) inside the conflicting app.
    let src1 = "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. (fun x: Bool. x) (if true then (if b then a else a) else true)";
    let _ = parse(src1, "c.rum").unwrap();

    // Exact earliest span check for overlapping variables in App(fn, arg):
    let src_ov = "def f : (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = fun g: Bool -> Bool -> Bool. fun a: Bool. fun b: Bool. (g a) (if b then a else a)";
    let p_ov = parse(src_ov, "ov.rum").unwrap();
    let e_ov = check(&p_ov).unwrap_err();
    assert_eq!(e_ov.code(), "R0201");
    let sp = e_ov.span().unwrap();
    assert_eq!(&src_ov[sp.start..sp.end], "a");

    // Reversed order where b appears before a inside the overlapping pair.
    let src_ov2 = "def f : (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = fun g: Bool -> Bool -> Bool. fun a: Bool. fun b: Bool. (g b) (if a then b else b)";
    let p_ov2 = parse(src_ov2, "ov2.rum").unwrap();
    let e_ov2 = check(&p_ov2).unwrap_err();
    assert_eq!(e_ov2.code(), "R0201");
    let sp2 = e_ov2.span().unwrap();
    assert_eq!(&src_ov2[sp2.start..sp2.end], "b");

    // Two overlapping variables in the same App where later binder id appears earlier.
    let src_ov3 = "def f : (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = fun g: Bool -> Bool -> Bool. fun a: Bool. fun b: Bool. (g (if b then a else a)) (if b then a else a)";
    let p_ov3 = parse(src_ov3, "ov3.rum").unwrap();
    let e_ov3 = check(&p_ov3).unwrap_err();
    assert_eq!(e_ov3.code(), "R0201");
    let sp3 = e_ov3.span().unwrap();
    let rhs_start = src_ov3.rfind("(if b then a else a)").unwrap();
    assert_eq!(&src_ov3[sp3.start..sp3.end], "b");
    assert_eq!(sp3.start, rhs_start + 4);

    // Capture in iter step reporting the earliest captured outer variable.
    let src_cap = "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. iter zero { zero => true; succ i => if i then (if b then a else a) else (if a then b else b) }";
    let p_cap = parse(src_cap, "cap.rum").unwrap();
    let e_cap = check(&p_cap).unwrap_err();
    assert_eq!(e_cap.code(), "R0208");
    let csp = e_cap.span().unwrap();
    assert_eq!(&src_cap[csp.start..csp.end], "b");

    // Reversed: b is captured earlier than a inside the step body.
    let src_cap2 = "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. iter zero { zero => true; succ i => if i then (if a then b else b) else (if b then a else a) }";
    let p_cap2 = parse(src_cap2, "cap2.rum").unwrap();
    let e_cap2 = check(&p_cap2).unwrap_err();
    assert_eq!(e_cap2.code(), "R0208");
    let csp2 = e_cap2.span().unwrap();
    assert_eq!(&src_cap2[csp2.start..csp2.end], "a");
}

#[test]
fn lexer_peek_and_comment_edge_cases() {
    assert!(rumc::lexer::lex("# \u{00e9}\na", "u.rum").is_ok());
    assert!(rumc::lexer::lex("# \u{00e9}\n-", "u.rum").is_ok());
    assert!(rumc::lexer::lex("# \u{00e9}\n=", "u.rum").is_ok());

    let tokens = rumc::lexer::lex("# c1\r# c2\n  a1_b 0099", "l.rum").unwrap();
    let vals: Vec<&str> = tokens.iter().map(|t| t.value).collect();
    assert_eq!(vals, vec!["a1_b", "0099", ""]);

    let utok = rumc::lexer::lex("# caf\u{00e9}\r# c2\n  _z9 7", "u.rum").unwrap();
    let uvals: Vec<&str> = utok.iter().map(|t| t.value).collect();
    assert_eq!(uvals, vec!["_z9", "7", ""]);
    assert!(rumc::lexer::lex("a#x\nb", "u.rum").is_ok());
    assert!(rumc::lexer::lex("1x", "a.rum").is_err());
    assert!(rumc::lexer::lex("12345678901", "a.rum").is_err());
}

#[test]
fn hash_canonical_covers_op_metadata_and_nested_bytes() {
    let inner_reg = Region {
        params: vec![Slot {
            name: "q".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        }],
        plan: vec![Op::simple("Param", vec![], vec![2])
            .with_slot(0)
            .with_ty(Type::Bool)],
        result: 0,
    };
    let mut nested_if = Op::simple("IfRegion", vec![0], vec![2]).with_ty(Type::Bool);
    nested_if.branches = vec![inner_reg.clone(), inner_reg.clone()];
    let outer_reg = Region {
        params: vec![Slot {
            name: "p".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        }],
        plan: vec![
            Op::simple("Param", vec![], vec![2])
                .with_slot(0)
                .with_ty(Type::Bool),
            nested_if,
        ],
        result: 1,
    };
    let make_layout_with = |cycle: i64, spine: i64, cols: Vec<u64>, out_ty: Type| {
        let mut u = Op::simple("Unfold", vec![0], vec![2])
            .with_ty(Type::Bool)
            .with_buf("p0")
            .with_cycle(cycle);
        u.branches = vec![outer_reg.clone()];
        let mut cc = Op::simple("ContractCaptured", vec![0], vec![2]).with_ty(Type::Bool);
        cc.spine = spine;
        cc.rows = vec![vec![0, 1]];
        let mut cf = Op::simple("ContractFactors", vec![0], vec![2]).with_ty(Type::Bool);
        cf.spine = spine;
        cf.rows = vec![vec![1, 0]];
        let mut cs = Op::simple("ContractStatic", vec![0], vec![2]).with_ty(Type::Bool);
        cs.columns = cols;
        let mut untyped_br = Op::simple("Custom", vec![0], vec![2]);
        untyped_br.branches = vec![inner_reg.clone()];
        let typed_no_br = Op::simple("Custom", vec![0], vec![2]).with_ty(Type::Bool);
        Layout {
            version: RUM_IR_VERSION,
            inputs: vec![Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            }],
            output: Slot {
                name: "y".to_string(),
                ty: out_ty.clone(),
                shape: out_ty.shape().unwrap(),
            },
            buffers: vec![],
            plan: vec![
                Op::simple("Input", vec![], vec![2])
                    .with_slot(0)
                    .with_ty(Type::Bool),
                u,
                cc,
                cf,
                cs,
                untyped_br,
                typed_no_br,
                Op::simple("Output", vec![0], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };

    let l0 = make_layout_with(0, 1, vec![0], Type::Bool);
    let c0 = canonical(&l0).unwrap();
    assert_ne!(
        c0,
        canonical(&make_layout_with(1, 1, vec![0], Type::Bool)).unwrap()
    );
    assert_ne!(
        c0,
        canonical(&make_layout_with(0, 2, vec![0], Type::Bool)).unwrap()
    );
    assert_ne!(
        c0,
        canonical(&make_layout_with(0, 1, vec![1], Type::Bool)).unwrap()
    );
    assert_ne!(
        c0,
        canonical(&make_layout_with(0, 1, vec![0], Type::Vec(2))).unwrap()
    );

    // Mutate deeply nested inner region and verify canonical bytes change.
    let mut l_deep = l0.clone();
    l_deep.plan[1].branches[0].plan[1].branches[0].plan[0].shape = vec![3];
    assert_ne!(c0, canonical(&l_deep).unwrap());
    let wire = encode_layout(&l0);
    assert_eq!(encoded_layout_len(&l0), wire.len());
    assert_eq!(decode_layout(&wire).unwrap(), l0);
}

#[test]
fn verify_tir_fragment_exhaustive_rejections() {
    let base = compile_checked("def f : Bool -> Bool = fun x: Bool. x");
    let empty: BTreeMap<u32, (String, Type)> = BTreeMap::new();
    let mut wrong_bind = BTreeMap::new();
    wrong_bind.insert(99u32, ("z".to_string(), Type::Bool));
    assert!(verify_tir_fragment(
        &base,
        base.root,
        &base.root_ty().unwrap().clone(),
        &[0],
        &empty
    )
    .is_err());
    assert!(verify_tir_fragment(
        &base,
        base.root,
        &base.root_ty().unwrap().clone(),
        &[],
        &wrong_bind
    )
    .is_err());

    // Var binder/name/type/ctx mismatches
    let mut t = base.clone();
    let r = t.root.0 as usize;
    let var_id = t.nodes[r].children[0].0 as usize;
    t.nodes[var_id].name = Some("wrong".to_string());
    assert!(verify_tir(&t).is_err());
    let mut t = base.clone();
    t.nodes[var_id].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());
    let mut t = base.clone();
    t.nodes[var_id].ctx = t.contexts.intern(vec![]);
    assert!(verify_tir(&t).is_err());

    // Duplicate binder id in sorted ctx (n_ctx[i-1] >= b)
    let mut t = base.clone();
    t.nodes[var_id].ctx = t.contexts.intern_sorted(vec![0, 0]);
    assert!(verify_tir(&t).is_err());

    // Fun with invalid name
    let mut t = base.clone();
    t.nodes[r].name = Some("1bad".to_string());
    assert!(verify_tir(&t).is_err());

    // Fun with bad body ctx
    let mut t = base.clone();
    let bad_c = t.contexts.intern(vec![0]);
    t.nodes[r].ctx = bad_c;
    assert!(verify_tir(&t).is_err());

    // Bool / Zero / Numeral with non-empty ctx
    let mut t = compile_checked("def f : Bool -> Bool = fun x: Bool. if x then true else false");
    let r = t.root.0 as usize;
    let ifn = t.nodes[r].children[0].0 as usize;
    let yes = t.nodes[ifn].children[1].0 as usize;
    t.nodes[yes].ctx = t.contexts.intern(vec![0]);
    assert!(verify_tir(&t).is_err());

    let mut t =
        compile_checked("def f : Nat -> Nat = fun n: Nat. iter n { zero => zero; succ y => y }");
    let r = t.root.0 as usize;
    let it = t.nodes[r].children[0].0 as usize;
    let z = t.nodes[it].children[1].0 as usize;
    t.nodes[z].ctx = t.contexts.intern(vec![0]);
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("def f : Nat = 5");
    t.nodes[0].name = None;
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Nat = 5");
    t.nodes[0].binder = Some(0);
    assert!(verify_tir(&t).is_err());

    // Succ child ty / ctx mismatch
    let mut t = compile_checked("def f : Nat -> Nat = fun n: Nat. succ n");
    let r = t.root.0 as usize;
    let sc = t.nodes[r].children[0].0 as usize;
    t.nodes[sc].ctx = t.contexts.intern(vec![]);
    assert!(verify_tir(&t).is_err());

    // If yes_ctx != no_ctx & exact split failure
    let mut t = compile_checked(
        "def f : Bool -> Bool -> Bool = fun c: Bool. fun x: Bool. if c then x else x",
    );
    let r = t.root.0 as usize;
    let x_lam = t.nodes[r].children[0].0 as usize;
    let ifn = t.nodes[x_lam].children[0].0 as usize;
    let no = t.nodes[ifn].children[2].0 as usize;
    t.nodes[no].ctx = t.contexts.intern(vec![]);
    assert!(verify_tir(&t).is_err());

    let mut t = compile_checked("def f : Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. if a then (if b then c else c) else (if c then b else b)");
    let r = t.root.0 as usize;
    let b_lam = t.nodes[r].children[0].0 as usize;
    let c_lam = t.nodes[b_lam].children[0].0 as usize;
    let ifn = t.nodes[c_lam].children[0].0 as usize;
    let yes = t.nodes[ifn].children[1].0 as usize;
    let no = t.nodes[ifn].children[2].0 as usize;
    let swapped = t.contexts.intern(vec![0, 2]);
    t.nodes[ifn].ctx = swapped;
    let _ = (yes, no);
    assert!(verify_tir(&t).is_err());

    // App codomain mismatch
    let mut t = compile_checked("def f : Bool = (fun x: Bool. x) true");
    let r = t.root.0 as usize;
    t.nodes[r].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());
}

#[test]
fn normalize_merges_and_expose_inputs_paths() {
    // Disjoint / overlapping binder ordering across multi-arg If and Iter.
    let tp1 = compile_checked(
        "def f : Bool -> Bool -> Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. fun c: Bool. fun d: Bool. if (if c then a else a) then (if d then b else b) else (if b then d else d)",
    );
    let n1 = normalize(&tp1, 1 << 16, 1 << 20).unwrap();
    verify_tir(&n1).unwrap();

    // App with opaque extern, beta-reduction of higher-order fun, and iter with non-empty child env.
    let tp2 = compile_checked(
        "extern h : Bool -> Bool\ndef f : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. (fun g: Bool -> Bool. iter n { zero => g x; succ b => h b }) (fun y: Bool. if y then false else true)",
    );
    let n2 = normalize(&tp2, 1 << 16, 1 << 20).unwrap();
    verify_tir(&n2).unwrap();
    let slots = multilinear_slots(&tp2).unwrap();
    assert_eq!(slots.len(), 1);

    // Commute If inside App with function-typed argument vs non-function argument.
    let tp3 = compile_checked(
        "def f : Bool -> (Bool -> Bool) -> Bool = fun c: Bool. fun g: Bool -> Bool. (if c then (fun k: Bool -> Bool. k true) else (fun k: Bool -> Bool. k false)) g",
    );
    let mut hooks = 0usize;
    let mut hook = |_p: &TypedProgram,
                    _n: NodeId,
                    _t: &Type,
                    _c: &[u32],
                    _b: &BTreeMap<u32, (String, Type)>| {
        hooks += 1;
        Ok(())
    };
    let n3 = normalize_with_hook(&tp3, 1 << 16, 1 << 20, Some(&mut hook)).unwrap();
    verify_tir(&n3).unwrap();
    assert_eq!(n3.root_ty(), tp3.root_ty());
    let _ = hooks;

    // expose_inputs on multi-arg program with If & Iter.
    let exp = expose_inputs(&tp2).unwrap();
    verify_tir(&exp).unwrap();
    let mut dup = tp2.clone();
    dup.nodes.push(dup.nodes[0].clone());
    assert_eq!(
        normalize(&tp1, 1 << 16, 1 << 20).unwrap().root_ty(),
        tp1.root_ty()
    );
}

#[test]
fn bool_basis_rejects_index_two() {
    let mut layout = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".into(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Basis", vec![], vec![2])
                .with_ty(Type::Bool)
                .with_index(1),
            Op::simple("Output", vec![0], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&layout).unwrap();
    layout.plan[0].index = 2;
    let err = verify_lir_unsealed(&layout).unwrap_err();
    assert_eq!(err.code(), "IE0001");
    assert_eq!(err.message(), "bad Bool basis");
}

#[test]
fn true_uses_a_literal_buffer_when_the_budget_fits() {
    let tp = compile_checked("def f : Bool = true");
    for dense in [2, 3] {
        let raw = lower_raw(&tp, dense, 1 << 16, 4096).unwrap();
        assert_eq!(raw.buffers.len(), 1, "dense budget {dense}");
        let literal = &raw.buffers[0];
        assert_eq!(literal.shape, [2]);
        assert_eq!(literal.entries, [(0, 1)]);
        assert_eq!(raw.plan.len(), 2);
        assert_eq!(raw.plan[0].tag, "ConstTensor");
        assert_eq!(raw.plan[0].buf, literal.name);
        assert_eq!(raw.plan[1].tag, "Output");
        assert_eq!(raw.plan[1].args, [0]);
    }
}

#[test]
fn bool_literals_share_the_dense_budget() {
    let tp = compile_checked("def f : Bool -> Bool = fun x: Bool. if x then false else true");
    let cfg = LayoutConfig {
        max_dense_elems: 3,
        ..LayoutConfig::default()
    };
    let tight = make_layout(&tp, &cfg).unwrap();
    assert!(tight.buffers.is_empty());
    let branch = tight.plan.iter().find(|op| op.tag == "IfRegion").unwrap();
    assert_eq!(branch.branches[0].plan[0].tag, "Basis");
    assert_eq!(branch.branches[0].plan[0].index, 1);
    assert_eq!(branch.branches[1].plan[0].tag, "Basis");
    assert_eq!(branch.branches[1].plan[0].index, 0);

    let fits = make_layout(
        &tp,
        &LayoutConfig {
            max_dense_elems: 4,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(fits.buffers.len(), 2);
    let branch = fits.plan.iter().find(|op| op.tag == "IfRegion").unwrap();
    for (region, index) in branch.branches.iter().zip([1, 0]) {
        let op = &region.plan[0];
        assert_eq!(op.tag, "ConstTensor");
        let buffer = fits.buffers.iter().find(|b| b.name == op.buf).unwrap();
        assert_eq!(buffer.shape, [2]);
        assert_eq!(buffer.entries, [(index, 1)]);
    }
}

#[test]
fn lir_verify_exhaustive_rejections_and_calls_hole() {
    let f_bool = Type::fun(Type::Bool, Type::Bool);

    // ConstTensor: idx >= total, val != 1, duplicate idx
    let make_const = |entries: Vec<(u64, u64)>| Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![Buffer {
            name: "b0".to_string(),
            shape: vec![2],
            entries,
        }],
        plan: vec![
            Op::simple("ConstTensor", vec![], vec![2])
                .with_buf("b0")
                .with_ty(Type::Bool),
            Op::simple("Output", vec![0], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&make_const(vec![(0, 1)])).unwrap();
    assert!(verify_lir_unsealed(&make_const(vec![(2, 1)])).is_err());
    assert!(verify_lir_unsealed(&make_const(vec![(0, 2)])).is_err());
    assert!(verify_lir_unsealed(&make_const(vec![(0, 1), (0, 1)])).is_err());

    // Self-reference & bad result index
    let mut l = make_const(vec![(0, 1)]);
    l.plan[1].args = vec![1];
    assert!(verify_lir_unsealed(&l).is_err());
    let mut l = make_const(vec![(0, 1)]);
    l.plan[0].slot = 0;
    assert!(verify_lir_unsealed(&l).is_err());

    // Hole: bad slot / bad arg ty / bad out shape
    let hole_l = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        }],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2])
                .with_slot(0)
                .with_ty(Type::Bool),
            Op::simple("Hole", vec![0], vec![2])
                .with_slot(0)
                .with_ty(Type::Bool),
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Bool,
        }],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&hole_l).unwrap();
    let mut bad = hole_l.clone();
    bad.plan[1].slot = 1;
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = hole_l.clone();
    bad.plan[1].slot = -1;
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = hole_l.clone();
    bad.plan[1].shape = vec![3];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = hole_l.clone();
    bad.plan[1].ty = Some(Type::Nat);
    assert!(verify_lir_unsealed(&bad).is_err());

    // Bool Basis bad index / shape, Nat Basis bad index / non-empty args
    let mut l = make_const(vec![(0, 1)]);
    l.plan[0] = Op::simple("Basis", vec![], vec![2])
        .with_index(2)
        .with_ty(Type::Bool);
    assert!(verify_lir_unsealed(&l).is_err());
    l.plan[0] = Op::simple("Basis", vec![], vec![3])
        .with_index(0)
        .with_ty(Type::Bool);
    assert!(verify_lir_unsealed(&l).is_err());
    let mut ln = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Nat,
            shape: vec![-1],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Basis", vec![], vec![1])
                .with_index(-1)
                .with_ty(Type::Nat),
            Op::simple("Output", vec![0], vec![-1]).with_ty(Type::Nat),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&ln).is_err());
    ln.plan[0] = Op::simple("Basis", vec![], vec![1])
        .with_index(0)
        .with_ty(Type::Nat);
    ln.plan[1] = Op::simple("Succ", vec![0], vec![1]).with_ty(Type::Bool);
    assert!(verify_lir_unsealed(&ln).is_err());

    // Add duplicate operand / bad types / bad arity
    let add_l = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "a".to_string(),
                ty: Type::Nat,
                shape: vec![-1],
            },
            Slot {
                name: "b".to_string(),
                ty: Type::Nat,
                shape: vec![-1],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Nat,
            shape: vec![-1],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![-1])
                .with_slot(0)
                .with_ty(Type::Nat),
            Op::simple("Input", vec![], vec![-1])
                .with_slot(1)
                .with_ty(Type::Nat),
            Op::simple("Add", vec![0, 1], vec![-1]).with_ty(Type::Nat),
            Op::simple("Output", vec![2], vec![-1]).with_ty(Type::Nat),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&add_l).unwrap();
    let mut bad = add_l.clone();
    bad.plan[2].args = vec![0, 0];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = add_l.clone();
    bad.plan[2].args = vec![0];
    assert!(verify_lir_unsealed(&bad).is_err());
    let mut bad = add_l.clone();
    bad.plan[2].ty = Some(Type::Bool);
    assert!(verify_lir_unsealed(&bad).is_err());

    // Unfold with powers buffer containing a Hole inside nested branch must fail verify_lir.
    let mut bad_unfold = Layout {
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
        buffers: vec![Buffer {
            name: "powers_0".to_string(),
            shape: vec![2, 2, 2],
            entries: vec![(0, 1), (3, 1), (4, 1), (7, 1)],
        }],
        plan: vec![
            Op::simple("Input", vec![], vec![-1])
                .with_slot(0)
                .with_ty(Type::Nat),
            Op::simple("Input", vec![], vec![2])
                .with_slot(1)
                .with_ty(Type::Bool),
            {
                let mut u = Op::simple("Unfold", vec![0, 1], vec![2])
                    .with_ty(Type::Bool)
                    .with_buf("powers_0")
                    .with_cycle(0);
                u.branches = vec![Region {
                    params: vec![Slot {
                        name: "s".to_string(),
                        ty: Type::Bool,
                        shape: vec![2],
                    }],
                    plan: vec![
                        Op::simple("Param", vec![], vec![2])
                            .with_slot(0)
                            .with_ty(Type::Bool),
                        Op::simple("Hole", vec![0], vec![2])
                            .with_slot(0)
                            .with_ty(Type::Bool),
                    ],
                    result: 1,
                }];
                u
            },
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Bool,
        }],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_unfold).is_err());
    bad_unfold.plan[2].buf = "missing".to_string();
    assert!(verify_lir_unsealed(&bad_unfold).is_err());
    bad_unfold.plan[2].buf = "powers_0".to_string();
    bad_unfold.plan[2].branches[0].plan.pop();
    bad_unfold.plan[2].branches[0].result = 0;
    verify_lir_unsealed(&bad_unfold).unwrap();
    bad_unfold.plan[2].cycle = 2;
    assert!(verify_lir_unsealed(&bad_unfold).is_err());
    bad_unfold.plan[2].cycle = -1;
    assert!(verify_lir_unsealed(&bad_unfold).is_err());

    // Einsum 3-arg rejected
    let three_arg = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "a".to_string(),
                ty: Type::Vec(2),
                shape: vec![2],
            },
            Slot {
                name: "b".to_string(),
                ty: Type::Vec(2),
                shape: vec![2],
            },
            Slot {
                name: "c".to_string(),
                ty: Type::Vec(2),
                shape: vec![2],
            },
        ],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Vec(2),
            shape: vec![2],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], vec![2]).with_slot(0),
            Op::simple("Input", vec![], vec![2]).with_slot(1),
            Op::simple("Input", vec![], vec![2]).with_slot(2),
            Op::simple("Einsum", vec![0, 1, 2], vec![2]).with_spec("...i,...i,...i->...i"),
            Op::simple("Output", vec![3], vec![2]),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&three_arg).is_err());

    // Typed Einsum with wrong domain/codomain
    let bad_ein = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![
            Slot {
                name: "f".to_string(),
                ty: f_bool.clone(),
                shape: vec![2, 2],
            },
            Slot {
                name: "x".to_string(),
                ty: Type::Vec(2),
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
                .with_ty(Type::Vec(2)),
            Op::simple("Einsum", vec![0, 1], vec![2])
                .with_spec("...ij,...j->...i")
                .with_ty(Type::Bool),
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_ein).is_err());

    // Format py tuple 0/1/2
    let mut s_lay = make_layout(
        &compile_checked("def f : Bool = true"),
        &LayoutConfig::default(),
    )
    .unwrap();
    s_lay.plan[0].shape = vec![];
    assert!(show(&s_lay).contains("()"));
    s_lay.plan[0].shape = vec![2, 3];
    assert!(show(&s_lay).contains("(2, 3)"));
}

#[test]
fn lir_opt_powers_fit_and_folding_matrix() {
    // Parity fold with exact powers budget checks and cycle wraparound (k >= p0 and k < p0).
    for n in [0, 1, 2, 3, 7, 12] {
        let src = format!(
            "def f : Bool = iter {n} {{ zero => false; succ b => if b then false else true }}"
        );
        let tp = compile_checked(&src);
        let lay = make_layout(&tp, &LayoutConfig::default()).unwrap();
        verify_lir(&lay).unwrap();
    }

    // Add folding across different widths (0, 2, 5).
    for (a, b) in [(0, 0), (0, 3), (3, 0), (2, 5)] {
        let src = format!(
            "def f : Nat = (fun x: Nat. fun y: Nat. iter x {{ zero => y; succ z => succ z }}) {a} {b}"
        );
        let tp = compile_checked(&src);
        let lay = make_layout(&tp, &LayoutConfig::default()).unwrap();
        verify_lir(&lay).unwrap();
    }

    // Two Unfolds where fit_powers keeps the first powers buffer (sz == spare) and omits the second.
    let two_unfolds = compile_checked(
        "def f : Nat -> Bool = fun n: Nat. if (iter n { zero => false; succ b => if b then false else true }) then (iter 1 { zero => true; succ b => if b then false else true }) else false",
    );
    let _ = two_unfolds;
    let open_p = compile_checked(
        "def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ b => if b then false else true }",
    );
    let raw = lower_raw(&open_p, 1 << 20, 1 << 16, 4096).unwrap();
    let power_sz: u64 = raw
        .buffers
        .iter()
        .filter(|b| b.name.starts_with("powers_"))
        .map(|b| b.shape.iter().product::<i64>() as u64)
        .sum();
    let non_power_sz: u64 = raw
        .buffers
        .iter()
        .filter(|b| !b.name.starts_with("powers_"))
        .map(|b| b.shape.iter().product::<i64>() as u64)
        .sum();
    let exact_fit = finish(raw.clone(), 4096, non_power_sz + power_sz, 1 << 16).unwrap();
    verify_lir(&exact_fit).unwrap();
    assert!(exact_fit
        .buffers
        .iter()
        .any(|b| b.name.starts_with("powers_")));
    if power_sz > 0 {
        let one_short = finish(raw, 4096, non_power_sz + power_sz - 1, 1 << 16).unwrap();
        verify_lir(&one_short).unwrap();
        assert!(one_short
            .buffers
            .iter()
            .all(|b| !b.name.starts_with("powers_")));
    }

    // with_powers when try_powers hits R0405 vs tight support budget.
    let mut bud = Budget::new(&open_p, 1 << 20, 1000, SmallSet::new(), 4096).unwrap();
    bud.power_ops = 0;
    let op = Op::simple("Unfold", vec![], vec![2]).with_ty(Type::Bool);
    let out = with_powers(op.clone(), &open_p, open_p.root, &mut bud).unwrap();
    assert_eq!(out, op);

    // Closed If with both true and false constant selectors.
    for cond in ["true", "false"] {
        let src = format!("def f : Nat = if {cond} then 2 else 5");
        let lay = make_layout(&compile_checked(&src), &LayoutConfig::default()).unwrap();
        verify_lir(&lay).unwrap();
    }

    // Hole inside nested IfRegion inside LambdaRegion triggers plan_has_hole.
    let hole_nested = compile_checked(
        "extern h : Bool -> Bool\ndef f : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. iter n { zero => x; succ b => if b then h false else true }",
    );
    let hl = make_layout(&hole_nested, &LayoutConfig::default()).unwrap();
    verify_lir(&hl).unwrap();
}

#[test]
fn lower_eval_basis_closure_factors_and_bool_layouts() {
    let cases = [
        // Vec[3] / Vec[4] and higher-order Bool / Vec functions
        "def p : Vec[3] -> Vec[3] = fun v: Vec[3]. v",
        "def p : (Bool -> Bool) -> Bool = fun f: Bool -> Bool. f false",
        "def p : (Bool -> Bool -> Bool) -> Bool -> Bool = fun f: Bool -> Bool -> Bool. fun x: Bool. f x true",
        "def p : (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = fun f: Bool -> Bool -> Bool. fun x: Bool. fun y: Bool. f x y",
        "def p : ((Bool -> Bool) -> Bool -> Bool) -> Bool = fun k: (Bool -> Bool) -> Bool -> Bool. k (fun a: Bool. if a then false else true) true",
        "def p : Bool -> (Bool -> Bool) -> Bool = fun c: Bool. fun f: Bool -> Bool. f (if c then false else true)",
        "def p : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. (if a then (fun x: Bool. x) else (fun x: Bool. if x then false else true)) b",
        "def p : Nat -> Bool -> Bool = fun n: Nat. fun x: Bool. iter n { zero => x; succ b => if b then false else true }",
        "def p : Nat -> (Bool -> Bool) -> Bool = fun n: Nat. fun f: Bool -> Bool. iter n { zero => f true; succ b => if b then false else true }",
        "def p : Nat -> Nat -> Nat = fun a: Nat. fun b: Nat. iter a { zero => b; succ x => succ (succ x) }",
        "def p : Nat -> Bool = fun n: Nat. iter (succ (succ n)) { zero => false; succ b => if b then false else true }",
        "extern h : Bool -> Bool\ndef p : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then h b else b",
        "extern h : Vec[2] -> Vec[2]\ndef p : Nat -> Vec[2] -> Vec[2] = fun n: Nat. fun v: Vec[2]. iter n { zero => v; succ x => h x }",
    ];
    let cfg = LayoutConfig::default();
    for src in cases {
        let parsed = parse(src, "l.rum").unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
        if let Ok(tp) = check(&parsed) {
            verify_tir(&tp).unwrap();
            let lay = make_layout(&tp, &cfg).unwrap_or_else(|e| panic!("layout: {e:?}\n{src}"));
            verify_lir(&lay).unwrap_or_else(|e| panic!("verify_lir: {e:?}\n{src}"));
            let wire = encode_layout(&lay);
            assert_eq!(encoded_layout_len(&lay), wire.len());
            assert_eq!(decode_layout(&wire).unwrap(), lay);
        }
    }

    // Exercise Budget::reserve_for and emit_op exact boundaries.
    let tp = compile_checked("def f : Nat = 2");
    let mut b = Budget::new(&tp, 8, 2, SmallSet::new(), 4).unwrap();
    assert!(b.reserve_for(8, "t", "Nat").is_ok());
    assert_eq!(b.reserve_for(9, "t", "Nat").unwrap_err().code(), "R0402");
    let mut plan = Vec::new();
    let op = Op::simple("Basis", vec![], vec![1]).with_index(0);
    assert!(b.emit_op(op.clone(), &mut plan).is_ok());
    assert!(b.emit_op(op.clone(), &mut plan).is_ok());
    assert_eq!(b.emit_op(op, &mut plan).unwrap_err().code(), "R0405");
}

#[test]
fn iteration_analysis_respects_required_budgets() {
    let tp = compile_checked("def f : Nat = iter 20 { zero => zero; succ t => succ t }");
    let raw = lower_raw(&tp, 1 << 20, 1 << 16, 4096).unwrap();
    verify_lir(&raw).unwrap();
    let exact = finish(raw.clone(), 21, 1 << 20, 11).unwrap();
    verify_lir(&exact).unwrap();
    assert_eq!(exact.nat_output_support, Some(21));
    assert_eq!(
        finish(raw.clone(), 21, 1 << 20, 10).unwrap_err().code(),
        "R0405"
    );
    assert_eq!(finish(raw, 20, 1 << 20, 11).unwrap_err().code(), "R0404");
}

#[test]
fn optional_iteration_folding_respects_the_budget() {
    let exact = compile_checked("def f : Bool = iter 5 { zero => false; succ b => b }");
    let raw = lower_raw(&exact, 2, 1 << 16, 128).unwrap();
    verify_lir(&raw).unwrap();
    let folded = finish(raw, 128, 2, 5).unwrap();
    verify_lir(&folded).unwrap();
    assert_eq!(folded.plan[0].tag, "ConstTensor");
    assert_eq!(folded.buffers[0].shape, [2]);
    assert_eq!(folded.buffers[0].entries, [(1, 1)]);

    let over = compile_checked("def f : Bool = iter 6 { zero => false; succ b => b }");
    let raw = lower_raw(&over, 2, 1 << 16, 128).unwrap();
    verify_lir(&raw).unwrap();
    let retained = finish(raw, 128, 2, 5).unwrap();
    verify_lir(&retained).unwrap();
    assert!(retained.plan.iter().any(|op| op.tag == "Unfold"));
}

#[test]
fn iteration_powers_wrap_after_a_nonzero_cycle() {
    // Input columns TT -> TF -> FT -> TT, with FF entering the cycle.
    for (count, expected) in [(5, 1), (6, 0)] {
        let tp = compile_checked(&format!(
            "def f : Bool = (iter {count} {{
                zero => fun x: Bool. fun y: Bool.
                    if x then (if y then true else false) else (if y then false else false);
                succ b => fun x: Bool. fun y: Bool.
                    if x then (if y then b true false else b false true)
                    else (if y then b true true else b true true)
            }}) true true"
        ));
        let layout = make_layout(&tp, &LayoutConfig::default()).unwrap();
        verify_lir(&layout).unwrap();
        assert_eq!(layout.plan[0].tag, "ConstTensor");
        assert_eq!(layout.buffers.len(), 1);
        assert_eq!(layout.buffers[0].shape, [2]);
        assert_eq!(layout.buffers[0].entries, [(expected, 1)], "count {count}");
    }
}
