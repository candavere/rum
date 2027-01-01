use std::collections::BTreeMap;

use rumc::check::check;
use rumc::hash::canonical;
use rumc::lexer::lex;
use rumc::lir::{verify_lir, Buffer, Layout, Op, Region, Slot, RUM_IR_VERSION};
use rumc::lir_opt::finish;
use rumc::lower::lower_raw;
use rumc::parse::parse;
use rumc::tir::{NodeId, TirKind, TirNode, TypedProgram};
use rumc::types::{CtxArena, Type, TypeArena};
use rumc::verify::verify_tir_fragment;
use rumc::Span;

fn sp(start: usize, end: usize) -> Span {
    Span::new("v.rum", start, end)
}

#[test]
fn lexer_malformed_numeral_exact_span() {
    let err = lex(" 12a", "n.rum").unwrap_err();
    assert_eq!(err.code(), "R0004");
    let s = err.span().unwrap();
    assert_eq!((s.start, s.end), (1, 4));
    let err2 = lex("  12_x9", "n.rum").unwrap_err();
    assert_eq!(err2.code(), "R0004");
    let s2 = err2.span().unwrap();
    assert_eq!((s2.start, s2.end), (2, 7));
}

#[test]
fn hash_nested_bytes_exact_length_prefix() {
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
    let mut op = Op::simple("Custom", vec![0], vec![2]);
    op.branches = vec![reg.clone()];
    let lay = Layout {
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
    };
    let canon = canonical(&lay).unwrap();
    let marker = br#"[[["Bool",[2]]],[["Param","#;
    let pos = canon
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("region payload missing in canonical bytes");
    let prefix = u64::from_le_bytes(canon[pos - 8..pos].try_into().unwrap()) as usize;
    assert_eq!(
        canon.len() - pos,
        prefix,
        "nested region length prefix must equal exact payload bytes"
    );
}

#[test]
fn verify_tir_fragment_single_condition_guards() {
    // Isolate is_exact_split: valid types, yes_ctx == no_ctx, valid child ctxs, but non-exact split.
    let mut types = TypeArena::new();
    let mut ctxs = CtxArena::new();
    let bt = types.intern(Type::Bool);
    let c_empty = ctxs.intern(vec![]);
    let c0 = ctxs.intern(vec![0]);
    let c01 = ctxs.intern(vec![0, 1]);
    let nodes = vec![
        TirNode {
            id: NodeId(0),
            kind: TirKind::Var,
            ty: bt,
            ctx: c0,
            span: sp(0, 1),
            binder: Some(0),
            name: Some("a".to_string()),
            children: vec![],
        },
        TirNode {
            id: NodeId(1),
            kind: TirKind::Var,
            ty: bt,
            ctx: c0,
            span: sp(2, 3),
            binder: Some(0),
            name: Some("a".to_string()),
            children: vec![],
        },
        TirNode {
            id: NodeId(2),
            kind: TirKind::Var,
            ty: bt,
            ctx: c0,
            span: sp(4, 5),
            binder: Some(0),
            name: Some("a".to_string()),
            children: vec![],
        },
        TirNode {
            id: NodeId(3),
            kind: TirKind::If,
            ty: bt,
            ctx: c01,
            span: sp(0, 6),
            binder: None,
            name: None,
            children: vec![NodeId(0), NodeId(1), NodeId(2)],
        },
    ];
    let mut binds = BTreeMap::new();
    binds.insert(0u32, ("a".to_string(), Type::Bool));
    binds.insert(1u32, ("b".to_string(), Type::Bool));
    let tp = TypedProgram {
        name: "f".to_string(),
        ty: bt,
        root: NodeId(3),
        source: "a b c ".to_string(),
        filename: "v.rum".to_string(),
        types,
        contexts: ctxs,
        nodes,
        shared: Default::default(),
        externs: vec![],
    };
    assert!(verify_tir_fragment(&tp, NodeId(3), &Type::Bool, &[0, 1], &binds).is_err());

    // Isolate Fun duplicate binder / duplicate name / bad body ctx individually.
    let mut types = TypeArena::new();
    let mut ctxs = CtxArena::new();
    let bt = types.intern(Type::Bool);
    let ft = types.intern(Type::fun(Type::Bool, Type::Bool));
    let c0 = ctxs.intern(vec![0]);
    let tp_bad_fun = TypedProgram {
        name: "f".to_string(),
        ty: ft,
        root: NodeId(1),
        source: "fun a: Bool. a".to_string(),
        filename: "v.rum".to_string(),
        types,
        contexts: ctxs,
        nodes: vec![
            TirNode {
                id: NodeId(0),
                kind: TirKind::Var,
                ty: bt,
                ctx: c0,
                span: sp(0, 1),
                binder: Some(0),
                name: Some("a".to_string()),
                children: vec![],
            },
            TirNode {
                id: NodeId(1),
                kind: TirKind::Fun,
                ty: ft,
                ctx: c_empty,
                span: sp(0, 2),
                binder: Some(0),
                name: Some("a".to_string()),
                children: vec![NodeId(0)],
            },
        ],
        shared: Default::default(),
        externs: vec![],
    };
    let mut b_only_0 = BTreeMap::new();
    b_only_0.insert(0u32, ("a".to_string(), Type::Bool));
    assert!(verify_tir_fragment(
        &tp_bad_fun,
        NodeId(1),
        &Type::fun(Type::Bool, Type::Bool),
        &[],
        &b_only_0
    )
    .is_err());

    let mut b_diff_name = BTreeMap::new();
    b_diff_name.insert(5u32, ("a".to_string(), Type::Bool));
    assert!(verify_tir_fragment(
        &tp_bad_fun,
        NodeId(1),
        &Type::fun(Type::Bool, Type::Bool),
        &[5],
        &b_diff_name
    )
    .is_err());

    // Isolate Succ wrong child ty only (ctx matches), and Numeral with non-empty ctx only.
    let mut types = TypeArena::new();
    let mut ctxs = CtxArena::new();
    let bt = types.intern(Type::Bool);
    let nt = types.intern(Type::Nat);
    let c_e = ctxs.intern(vec![]);
    let tp_succ = TypedProgram {
        name: "f".to_string(),
        ty: nt,
        root: NodeId(1),
        source: "succ x".to_string(),
        filename: "v.rum".to_string(),
        types,
        contexts: ctxs,
        nodes: vec![
            TirNode {
                id: NodeId(0),
                kind: TirKind::True,
                ty: bt,
                ctx: c_e,
                span: sp(0, 1),
                binder: None,
                name: None,
                children: vec![],
            },
            TirNode {
                id: NodeId(1),
                kind: TirKind::Succ,
                ty: nt,
                ctx: c_e,
                span: sp(0, 2),
                binder: None,
                name: None,
                children: vec![NodeId(0)],
            },
        ],
        shared: Default::default(),
        externs: vec![],
    };
    assert!(verify_tir_fragment(&tp_succ, NodeId(1), &Type::Nat, &[], &BTreeMap::new()).is_err());

    // Numeral valid type/digits but non-empty ctx.
    let mut types = TypeArena::new();
    let mut ctxs = CtxArena::new();
    let nt = types.intern(Type::Nat);
    let c0 = ctxs.intern(vec![0]);
    let tp_num = TypedProgram {
        name: "f".to_string(),
        ty: nt,
        root: NodeId(0),
        source: "3".to_string(),
        filename: "v.rum".to_string(),
        types,
        contexts: ctxs,
        nodes: vec![TirNode {
            id: NodeId(0),
            kind: TirKind::Numeral,
            ty: nt,
            ctx: c0,
            span: sp(0, 1),
            binder: None,
            name: Some("3".to_string()),
            children: vec![],
        }],
        shared: Default::default(),
        externs: vec![],
    };
    let mut bn = BTreeMap::new();
    bn.insert(0u32, ("a".to_string(), Type::Bool));
    assert!(verify_tir_fragment(&tp_num, NodeId(0), &Type::Nat, &[0], &bn).is_err());
}

#[test]
fn lir_opt_asserts_exact_folded_coords_and_powers_buffer() {
    // 1. Verify try_powers exact buffer shape and entries on parity.
    let parity_src =
        "def f : Nat -> Bool = fun n: Nat. iter n { zero => false; succ b => if b then false else true }";
    let tp = check(&parse(parity_src, "p.rum").unwrap()).unwrap();
    let raw = lower_raw(&tp, 1 << 20, 1 << 16, 4096).unwrap();
    let pbuf = raw
        .buffers
        .iter()
        .find(|b| b.name.starts_with("powers_"))
        .unwrap();
    assert_eq!(pbuf.shape, vec![2, 2, 2]);
    // Power 0 = I ([0, 3]), Power 1 = flip ([5, 6])
    assert_eq!(pbuf.entries, vec![(0, 1), (3, 1), (5, 1), (6, 1)]);

    // 2. Verify Shift(Basis(2)) passed as Unfold count distinguishes coord 3 (odd) vs coord 2 (even).
    let f_bool = Type::fun(Type::Bool, Type::Bool);
    let mat_buf = Buffer {
        name: "flip".to_string(),
        shape: vec![2, 2],
        entries: vec![(1, 1), (2, 1)],
    };
    let pow_buf = pbuf.clone();
    let make_shifted = |base_idx: i64| {
        let mut u = Op::simple("Unfold", vec![1, 2], vec![2])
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
                Op::simple("Basis", vec![], vec![-1])
                    .with_index(base_idx)
                    .with_ty(Type::Nat),
                Op::simple("Shift", vec![0], vec![-1]).with_ty(Type::Nat),
                Op::simple("Basis", vec![], vec![2])
                    .with_index(0)
                    .with_ty(Type::Bool),
                u,
                Op::simple("Output", vec![3], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    let s2 = finish(make_shifted(2), 16, 1024, 1024).unwrap();
    let s1 = finish(make_shifted(1), 16, 1024, 1024).unwrap();
    verify_lir(&s2).unwrap();
    verify_lir(&s1).unwrap();
    // base=2 -> shift=3 (odd) -> flip(e0)=e1; base=1 -> shift=2 (even) -> id(e0)=e0.
    assert_ne!(canonical(&s2).unwrap(), canonical(&s1).unwrap());
    let _ = f_bool;

    // 3. IfRegion selecting between Basis(2) and Basis(1) fed into Unfold count.
    let make_if_unfold = |sel_idx: i64| {
        let mut if_op = Op::simple("IfRegion", vec![0], vec![-1]).with_ty(Type::Nat);
        if_op.branches = vec![
            Region {
                params: vec![],
                plan: vec![Op::simple("Basis", vec![], vec![-1])
                    .with_index(2)
                    .with_ty(Type::Nat)],
                result: 0,
            },
            Region {
                params: vec![],
                plan: vec![Op::simple("Basis", vec![], vec![-1])
                    .with_index(1)
                    .with_ty(Type::Nat)],
                result: 0,
            },
        ];
        let mut u = Op::simple("Unfold", vec![1, 2], vec![2])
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
            buffers: vec![pow_buf.clone()],
            plan: vec![
                Op::simple("Basis", vec![], vec![2])
                    .with_index(sel_idx)
                    .with_ty(Type::Bool),
                if_op,
                Op::simple("Basis", vec![], vec![2])
                    .with_index(0)
                    .with_ty(Type::Bool),
                u,
                Op::simple("Output", vec![3], vec![2]).with_ty(Type::Bool),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    let iu0 = finish(make_if_unfold(0), 16, 1024, 1024).unwrap();
    let iu1 = finish(make_if_unfold(1), 16, 1024, 1024).unwrap();
    verify_lir(&iu0).unwrap();
    verify_lir(&iu1).unwrap();
    assert_ne!(canonical(&iu0).unwrap(), canonical(&iu1).unwrap());

    // 4. Nat Unfold with count=0 vs count=2 yields distinct Nat supports.
    let make_nat_unfold = |n: i64| {
        let mut u = Op::simple("Unfold", vec![0, 1], vec![-1]).with_ty(Type::Nat);
        u.branches = vec![Region {
            params: vec![Slot {
                name: "s".to_string(),
                ty: Type::Nat,
                shape: vec![-1],
            }],
            plan: vec![
                Op::simple("Param", vec![], vec![-1])
                    .with_slot(0)
                    .with_ty(Type::Nat),
                Op::simple("Shift", vec![0], vec![-1]).with_ty(Type::Nat),
            ],
            result: 1,
        }];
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
                Op::simple("Basis", vec![], vec![-1])
                    .with_index(n)
                    .with_ty(Type::Nat),
                Op::simple("Basis", vec![], vec![-1])
                    .with_index(1)
                    .with_ty(Type::Nat),
                u,
                Op::simple("Output", vec![2], vec![-1]).with_ty(Type::Nat),
            ],
            holes: vec![],
            hash: String::new(),
            nat_output_support: None,
        }
    };
    let u0 = finish(make_nat_unfold(0), 16, 1024, 1024).unwrap();
    let u2 = finish(make_nat_unfold(2), 16, 1024, 1024).unwrap();
    assert_eq!(u0.nat_output_support, Some(2));
    assert_eq!(u2.nat_output_support, Some(4));
}
