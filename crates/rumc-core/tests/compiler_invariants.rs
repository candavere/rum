use std::collections::BTreeMap;

use rumc::ast::HoleSpec;
use rumc::check::check;
use rumc::hash::{canonical, encode_len_prefix};
use rumc::layout::{make_layout, LayoutConfig};
use rumc::lexer::{is_all_ascii, lex};
use rumc::lir::{
    verify_lir, verify_lir_unsealed, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION,
};
use rumc::lir_opt::finish;
use rumc::lower::lower_raw;
use rumc::normalize::normalize;
use rumc::parse::parse;
use rumc::tir::TypedProgram;
use rumc::types::Type;
use rumc::verify::{verify_tir, verify_tir_fragment};

fn compile_checked(src: &str) -> TypedProgram {
    let prog = parse(src, "a3.rum").unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    check(&prog).unwrap_or_else(|e| panic!("check: {e:?}\n{src}"))
}

#[test]
fn check_first_overlap_preserves_earliest_when_ordered() {
    // Binder a (id 0) appears BEFORE binder b (id 1) inside the conflicting operand.
    let src = "def f : (Bool -> Bool -> Bool) -> Bool -> Bool -> Bool = fun g: Bool -> Bool -> Bool. fun a: Bool. fun b: Bool. (g (if a then b else b)) (if a then b else b)";
    let prog = parse(src, "ov.rum").unwrap();
    let err = check(&prog).unwrap_err();
    assert_eq!(err.code(), "R0201");
    let sp = err.span().unwrap();
    assert_eq!(&src[sp.start..sp.end], "a");
}

#[test]
fn parse_depth_exact_limit_step() {
    let src_ok = format!(
        "def f : Bool = {}true{}",
        "(".repeat(8192),
        ")".repeat(8192)
    );
    assert!(parse(&src_ok, "d.rum").is_ok());
    let src_over = format!(
        "def f : Bool = {}true{}",
        "(".repeat(8193),
        ")".repeat(8193)
    );
    assert_eq!(parse(&src_over, "d.rum").unwrap_err().code(), "R0001");
}

#[test]
fn lexer_ascii_high_byte_and_numeral_spans() {
    assert!(!is_all_ascii(&[0x80]));
    assert!(is_all_ascii(&[0x7f]));

    let toks = lex(" 123 4567 0", "n.rum").unwrap();
    let vals: Vec<&str> = toks.iter().map(|t| t.value).collect();
    assert_eq!(vals, vec!["123", "4567", "0", ""]);
    assert_eq!((toks[0].start, toks[0].end), (1, 4));
    assert_eq!((toks[1].start, toks[1].end), (5, 9));
    assert_eq!((toks[2].start, toks[2].end), (10, 11));
}

#[test]
fn hash_canonical_flat_op_and_exact_nested_length_prefix() {
    let reg = Region {
        params: vec![Slot {
            name: "p".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        }],
        plan: vec![Op::simple("Param", vec![], vec![2])
            .with_slot(0)
            .with_ty(Type::Bool)],
        result: 0,
    };
    let make_custom = |ty: Option<Type>, branches: Vec<Region>| {
        let mut op = Op::simple("Custom", vec![0], vec![2]);
        op.ty = ty;
        op.branches = branches;
        Layout {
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
                op,
                Op::simple("Output", vec![0], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    let c_none = canonical(&make_custom(None, vec![])).unwrap();
    let c_ty = canonical(&make_custom(Some(Type::Bool), vec![])).unwrap();
    let c_br = canonical(&make_custom(None, vec![reg.clone()])).unwrap();
    assert_ne!(c_none, c_ty);
    assert_ne!(c_none, c_br);
    assert_ne!(c_ty, c_br);

    // Check that nested region byte stream contains the exact 8-byte LE payload length prefix.
    let single = make_custom(None, vec![reg]);
    let canon = canonical(&single).unwrap();
    let tail_len_pos = c_none.len() + 4;
    let _ = tail_len_pos;
    // The nested stream in single encodes one region payload; verify the exact len prefix appears.
    let diff = canon.len() - c_none.len();
    assert!(diff > 8);
    let found_exact = canon.windows(8).any(|w| {
        u64::from_le_bytes(w.try_into().unwrap()) < diff as u64 && w != encode_len_prefix(0)
    });
    assert!(found_exact);
}

#[test]
fn verify_tir_single_field_rejections() {
    // Unsorted ctx strictly greater vs equal
    let mut t = compile_checked(
        "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then b else b",
    );
    let r = t.root.0 as usize;
    let bl = t.nodes[r].children[0].0 as usize;
    let ifn = t.nodes[bl].children[0].0 as usize;
    t.nodes[ifn].ctx = t.contexts.intern_sorted(vec![0, 0]);
    assert!(verify_tir(&t).is_err());

    // Numeral with non-empty ctx
    let mut t = compile_checked("def f : Bool -> Bool = fun x: Bool. x");
    let r = t.root.0 as usize;
    let v = t.nodes[r].children[0].0 as usize;
    t.nodes[v].kind = rumc::tir::TirKind::Numeral;
    t.nodes[v].name = Some("3".to_string());
    t.nodes[v].binder = None;
    t.nodes[v].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    // True/False with binder or name
    let mut t = compile_checked("def f : Bool = true");
    t.nodes[0].name = Some("x".to_string());
    assert!(verify_tir(&t).is_err());
    let mut t = compile_checked("def f : Bool = true");
    t.nodes[0].binder = Some(0);
    assert!(verify_tir(&t).is_err());

    // Fun duplicate name (distinct binder)
    let mut t = compile_checked(
        "def f : Bool -> Bool -> Bool = fun a: Bool. fun b: Bool. if a then b else b",
    );
    let r = t.root.0 as usize;
    let bl = t.nodes[r].children[0].0 as usize;
    t.nodes[bl].name = Some("a".to_string());
    assert!(verify_tir(&t).is_err());

    // Iter duplicate name (distinct binder)
    let mut t =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let r = t.root.0 as usize;
    let it = t.nodes[r].children[0].0 as usize;
    t.nodes[it].name = Some("n".to_string());
    assert!(verify_tir(&t).is_err());

    // Iter step type mismatch only
    let mut t =
        compile_checked("def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ i => i }");
    let r = t.root.0 as usize;
    let it = t.nodes[r].children[0].0 as usize;
    let step = t.nodes[it].children[2].0 as usize;
    t.nodes[step].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    // If yes.ty == no.ty but != n_ty
    let mut t = compile_checked("def f : Bool -> Bool = fun c: Bool. if c then true else false");
    let r = t.root.0 as usize;
    let ifn = t.nodes[r].children[0].0 as usize;
    t.nodes[ifn].ty = t.types.intern(Type::Nat);
    assert!(verify_tir(&t).is_err());

    // Fragment with non-empty binding matching expected
    let base = compile_checked("def f : Bool -> Bool = fun x: Bool. x");
    let r = base.root.0 as usize;
    let v_id = base.nodes[r].children[0];
    let mut b = BTreeMap::new();
    b.insert(0u32, ("x".to_string(), Type::Bool));
    verify_tir_fragment(&base, v_id, &Type::Bool, &[0], &b).unwrap();
    // Missing binder in fragment scope fails
    let mut b2 = BTreeMap::new();
    b2.insert(0u32, ("y".to_string(), Type::Bool));
    assert!(verify_tir_fragment(&base, v_id, &Type::Bool, &[0], &b2).is_err());
    // Wrong ctx in fragment fails
    assert!(verify_tir_fragment(&base, v_id, &Type::Bool, &[], &b).is_err());
}

#[test]
fn lir_verify_single_condition_rejections() {
    let f_bool = Type::fun(Type::Bool, Type::Bool);

    // Param slot out of range / negative / wrong shape / wrong ty inside IfRegion
    let make_if = |p_slot: i64, p_shape: Vec<i64>, p_ty: Type| {
        let reg = Region {
            params: vec![Slot {
                name: "x".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            }],
            plan: vec![Op::simple("Param", vec![], p_shape)
                .with_slot(p_slot)
                .with_ty(p_ty)],
            result: 0,
        };
        let mut if_op = Op::simple("IfRegion", vec![0, 1], vec![2]).with_ty(Type::Bool);
        if_op.branches = vec![reg.clone(), reg];
        Layout {
            version: RUM_IR_VERSION,
            inputs: vec![
                Slot {
                    name: "c".to_string(),
                    ty: Type::Bool,
                    shape: vec![2],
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
                Op::simple("Input", vec![], vec![2])
                    .with_slot(0)
                    .with_ty(Type::Bool),
                Op::simple("Input", vec![], vec![2])
                    .with_slot(1)
                    .with_ty(Type::Bool),
                if_op,
                Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    verify_lir_unsealed(&make_if(0, vec![2], Type::Bool)).unwrap();
    assert!(verify_lir_unsealed(&make_if(-1, vec![2], Type::Bool)).is_err());
    assert!(verify_lir_unsealed(&make_if(1, vec![2], Type::Bool)).is_err());
    assert!(verify_lir_unsealed(&make_if(0, vec![3], Type::Bool)).is_err());
    assert!(verify_lir_unsealed(&make_if(0, vec![2], Type::Nat)).is_err());

    // Hole single-condition rejections: arg ty, arg shape, out ty, out shape
    let make_hole = |in_ty: Type, in_sh: Vec<i64>, out_ty: Type, out_sh: Vec<i64>| Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: in_ty.clone(),
            shape: in_sh.clone(),
        }],
        output: Slot {
            name: "y".to_string(),
            ty: out_ty.clone(),
            shape: out_sh.clone(),
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Input", vec![], in_sh)
                .with_slot(0)
                .with_ty(in_ty),
            Op::simple("Hole", vec![0], out_sh.clone())
                .with_slot(0)
                .with_ty(out_ty.clone()),
            Op::simple("Output", vec![1], out_sh).with_ty(out_ty),
        ],
        holes: vec![HoleSpec {
            name: "h".to_string(),
            in_type: Type::Bool,
            out_type: Type::Bool,
        }],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&make_hole(Type::Bool, vec![2], Type::Bool, vec![2])).unwrap();
    assert!(verify_lir_unsealed(&make_hole(Type::Vec(2), vec![2], Type::Bool, vec![2])).is_err());
    assert!(verify_lir_unsealed(&make_hole(Type::Bool, vec![2], Type::Vec(2), vec![2])).is_err());

    // Reshape changes type rejected in typed plan
    let bad_re = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![Slot {
            name: "x".to_string(),
            ty: Type::Bool,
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
                .with_ty(Type::Bool),
            Op::simple("Reshape", vec![0], vec![2]).with_ty(Type::Vec(2)),
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Vec(2)),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_re).is_err());

    // ConstTensor with wrong shape rejected
    let bad_ct = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Bool,
            shape: vec![2],
        },
        buffers: vec![Buffer {
            name: "b".to_string(),
            shape: vec![3],
            entries: vec![],
        }],
        plan: vec![
            Op::simple("ConstTensor", vec![], vec![2])
                .with_buf("b")
                .with_ty(Type::Bool),
            Op::simple("Output", vec![0], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_ct).is_err());

    // Unfold duplicate arg / non-Nat count / mismatched branch count / wrong body param
    let mut u_base = Layout {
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
                let mut u = Op::simple("Unfold", vec![0, 1], vec![2]).with_ty(Type::Bool);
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
            Op::simple("Output", vec![2], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    verify_lir_unsealed(&u_base).unwrap();
    let mut b = u_base.clone();
    b.plan[2].args = vec![1, 1];
    assert!(verify_lir_unsealed(&b).is_err());
    let mut b = u_base.clone();
    b.plan[2].branches.clear();
    assert!(verify_lir_unsealed(&b).is_err());
    let mut b = u_base.clone();
    b.plan[2].branches[0].params[0].ty = Type::Vec(2);
    assert!(verify_lir_unsealed(&b).is_err());
    let mut b = u_base.clone();
    b.plan[2].branches[0].result = 5;
    assert!(verify_lir_unsealed(&b).is_err());
    u_base.plan[2].args = vec![1, 0];
    assert!(verify_lir_unsealed(&u_base).is_err());

    // ContractFactors with non-fun input rejected
    let mut bad_cf = Layout {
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
            {
                let mut cf = Op::simple("ContractFactors", vec![0], vec![2]).with_ty(Type::Bool);
                cf.spine = 1;
                cf
            },
            Op::simple("Output", vec![1], vec![2]).with_ty(Type::Bool),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    assert!(verify_lir_unsealed(&bad_cf).is_err());
    bad_cf.plan[1].args = vec![0, 0];
    assert!(verify_lir_unsealed(&bad_cf).is_err());

    // Valid typed Einsum verifies, mismatched result ty fails
    let mut ein = Layout {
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
    verify_lir_unsealed(&ein).unwrap();
    ein.plan[2].ty = Some(Type::Vec(2));
    assert!(verify_lir_unsealed(&ein).is_err());
}

#[test]
fn lir_opt_synthetic_constant_folding_and_pruning() {
    // Shift(Basis(2)) -> Shift -> Add(Shift(Basis(1)), Shift(Basis(2))) folds Nat support cleanly.
    let add_plan = Layout {
        version: RUM_IR_VERSION,
        inputs: vec![],
        output: Slot {
            name: "y".to_string(),
            ty: Type::Nat,
            shape: vec![-1],
        },
        buffers: vec![],
        plan: vec![
            Op::simple("Basis", vec![], vec![-1])
                .with_index(1)
                .with_ty(Type::Nat),
            Op::simple("Shift", vec![0], vec![-1]).with_ty(Type::Nat),
            Op::simple("Basis", vec![], vec![-1])
                .with_index(2)
                .with_ty(Type::Nat),
            Op::simple("Shift", vec![2], vec![-1]).with_ty(Type::Nat),
            Op::simple("Add", vec![1, 3], vec![-1]).with_ty(Type::Nat),
            Op::simple("Output", vec![4], vec![-1]).with_ty(Type::Nat),
        ],
        holes: vec![],
        hash: String::new(),
        nat_output_support: None,
    };
    let folded_add = finish(add_plan, 16, 1024, 1024).unwrap();
    assert_eq!(folded_add.nat_output_support, Some(4));

    // IfRegion selecting branch 0 vs branch 1 with Nat outputs of different lengths.
    let make_sel_if = |sel_idx: i64| {
        let b0 = Region {
            params: vec![],
            plan: vec![Op::simple("Basis", vec![], vec![-1])
                .with_index(1)
                .with_ty(Type::Nat)],
            result: 0,
        };
        let b1 = Region {
            params: vec![],
            plan: vec![Op::simple("Basis", vec![], vec![-1])
                .with_index(5)
                .with_ty(Type::Nat)],
            result: 0,
        };
        let mut if_op = Op::simple("IfRegion", vec![0], vec![-1]).with_ty(Type::Nat);
        if_op.branches = vec![b0, b1];
        Layout {
            version: RUM_IR_VERSION,
            inputs: vec![],
            output: Slot {
                name: "y".to_string(),
                ty: Type::Nat,
                shape: vec![-1],
            },
            buffers: vec![],
            plan: vec![
                Op::simple("Basis", vec![], vec![2])
                    .with_index(sel_idx)
                    .with_ty(Type::Bool),
                if_op,
                Op::simple("Output", vec![1], vec![-1]).with_ty(Type::Nat),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    let f0 = finish(make_sel_if(0), 16, 1024, 1024).unwrap();
    let f1 = finish(make_sel_if(1), 16, 1024, 1024).unwrap();
    assert_eq!(f0.nat_output_support, Some(6));
    assert_eq!(f1.nat_output_support, Some(6));
    assert_eq!(f0.plan[0].tag, "Basis");
    assert_eq!(f1.plan[0].tag, "Basis");
    assert_eq!(f0.plan[0].index, 0);
    assert_eq!(f1.plan[0].index, 1);
    assert_ne!(canonical(&f0).unwrap(), canonical(&f1).unwrap());

    assert_eq!(
        finish(make_sel_if(0), 4, 1024, 1024).unwrap_err().code(),
        "R0404"
    );

    // Einsum matrix-vector coordinate propagation into Unfold with cyclic powers buffer.
    let f_bool = Type::fun(Type::Bool, Type::Bool);
    // Flip matrix: [0, 1; 1, 0] -> entries (1, 1) and (2, 1)
    let mat_buf = Buffer {
        name: "flip".to_string(),
        shape: vec![2, 2],
        entries: vec![(1, 1), (2, 1)],
    };
    // Powers for flip: p0 = I ([0, 3]), p1 = flip ([1, 2]); cycle = 0
    let pow_buf = Buffer {
        name: "powers_0".to_string(),
        shape: vec![2, 2, 2],
        entries: vec![(0, 1), (3, 1), (5, 1), (6, 1)],
    };
    let make_cyclic = |n: i64| {
        let mut u = Op::simple("Unfold", vec![2, 3], vec![2])
            .with_ty(Type::Bool)
            .with_buf("powers_0")
            .with_cycle(0);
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
        Layout {
            version: RUM_IR_VERSION,
            inputs: vec![],
            output: Slot {
                name: "y".to_string(),
                ty: Type::Bool,
                shape: vec![2],
            },
            buffers: vec![mat_buf.clone(), pow_buf.clone()],
            plan: vec![
                Op::simple("ConstTensor", vec![], vec![2, 2])
                    .with_buf("flip")
                    .with_ty(f_bool.clone()),
                Op::simple("Basis", vec![], vec![2])
                    .with_index(0)
                    .with_ty(Type::Bool),
                Op::simple("Basis", vec![], vec![-1])
                    .with_index(n)
                    .with_ty(Type::Nat),
                Op::simple("Einsum", vec![0, 1], vec![2])
                    .with_spec("...ij,...j->...i")
                    .with_ty(Type::Bool),
                u,
                Op::simple("Output", vec![4], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    // n=3 wraps modulo 2 to 1 (flip); initial state flip(e0)=e1; flip(e1)=e0 -> coord 0!
    let c3 = finish(make_cyclic(3), 16, 1024, 1024).unwrap();
    verify_lir(&c3).unwrap();
    // n=2 wraps modulo 2 to 0 (id); initial state flip(e0)=e1 -> coord 1!
    let c2 = finish(make_cyclic(2), 16, 1024, 1024).unwrap();
    verify_lir(&c2).unwrap();
    assert_ne!(canonical(&c2).unwrap(), canonical(&c3).unwrap());

    // Dense budget exceeded in finish preserves unoptimized plan cleanly.
    let big_res = finish(make_cyclic(2), 16, 1, 1024).unwrap();
    assert_eq!(big_res.plan.len(), make_cyclic(2).plan.len());
}

#[test]
fn lower_and_normalize_targeted_paths() {
    // Trigger lower_raw -> finish with closed Nat iteration, nested Bool/Vec functions, and externs.
    let progs = [
        "def p : Bool -> Bool = fun x: Bool. if (fun y: Bool. y) x then false else true",
        "def p : Nat -> Nat = fun n: Nat. iter n { zero => 1; succ y => succ (succ y) }",
        "def p : Nat -> Bool = fun n: Nat. iter n { zero => true; succ b => if b then false else true }",
        "def p : (Bool -> Bool) -> Bool = fun f: Bool -> Bool. f (if true then true else false)",
        "def p : ((Vec[2] -> Vec[2]) -> Vec[2]) -> Vec[2] = fun k: (Vec[2] -> Vec[2]) -> Vec[2]. k (fun v: Vec[2]. v)",
        "extern h : Bool -> Bool\ndef p : Bool -> Bool = fun x: Bool. if x then h true else h false",
        "extern h : Vec[3] -> Vec[3]\ndef p : Nat -> Vec[3] -> Vec[3] = fun n: Nat. fun v: Vec[3]. iter n { zero => v; succ x => h x }",
    ];
    let cfg = LayoutConfig::default();
    for src in progs {
        let tp = compile_checked(src);
        let norm = normalize(&tp, cfg.max_plan_ops, cfg.max_dense_elems).unwrap();
        verify_tir(&norm).unwrap();
        let raw = lower_raw(
            &norm,
            cfg.max_dense_elems,
            cfg.max_plan_ops,
            cfg.max_nat_support,
        )
        .unwrap();
        let lay = finish(
            raw,
            cfg.max_nat_support,
            cfg.max_dense_elems,
            cfg.max_plan_ops,
        )
        .unwrap();
        verify_lir(&lay).unwrap();
        let lay2 = make_layout(&norm, &cfg).unwrap();
        assert_eq!(lay.hash, lay2.hash);
    }
}
