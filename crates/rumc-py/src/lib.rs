use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString, PyTuple};
use pyo3_stub_gen::define_stub_info_gatherer;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

struct IntTuple(Vec<i64>);

impl<'py> IntoPyObject<'py> for IntTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyTuple::new(py, self.0)
    }
}

impl pyo3_stub_gen::PyStubType for IntTuple {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        pyo3_stub_gen::TypeInfo::builtin("tuple[int, ...]")
    }
}
use rumc::{
    Buffer, CtxArena, Expr, ExternDecl, HoleSpec, Layout, LayoutConfig, NodeId, Op, Program,
    Region, RumError, Slot, Span, TirKind, TirNode, Type, TypeArena, TypedProgram, RUM_IR_VERSION,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const PY_PACKAGE_VERSION: &str = "0.1.0.dev0";

fn rum_err_to_py(py: Python<'_>, err: RumError) -> PyErr {
    let rum_errors = match py.import("rumc.errors") {
        Ok(m) => m,
        Err(e) => return e,
    };
    let rum_frontend = match py.import("rumc.frontend") {
        Ok(m) => m,
        Err(e) => return e,
    };
    let span_obj = match err.span() {
        Some(s) => match span_to_py(py, s, &rum_frontend) {
            Ok(o) => o,
            Err(e) => return e,
        },
        None => py.None().into_bound(py),
    };
    if err.is_ir_violation() {
        let ir_violation = match rum_frontend.getattr("IrViolation") {
            Ok(c) => c,
            Err(e) => return e,
        };
        let node_cls = match rum_frontend.getattr("Node") {
            Ok(c) => c,
            Err(e) => return e,
        };
        let nid = err.violation_node_id().unwrap_or(0);
        let msg = err
            .message()
            .strip_prefix(&format!("node {nid}: "))
            .unwrap_or_else(|| err.message());
        let bool_ty = match rum_frontend.getattr("BOOL") {
            Ok(b) => b,
            Err(e) => return e,
        };
        let dummy_node = match node_cls.call1((nid, "Var", bool_ty, PyTuple::empty(py), span_obj)) {
            Ok(n) => n,
            Err(e) => return e,
        };
        match ir_violation.call1((dummy_node, msg)) {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    } else if err.span().is_some()
        && (err.code().starts_with("R00")
            || err.code().starts_with("R01")
            || err.code().starts_with("R02"))
    {
        let diag_cls = match rum_frontend.getattr("Diagnostic") {
            Ok(c) => c,
            Err(e) => return e,
        };
        let mut rel_vec = Vec::with_capacity(err.related().len());
        for s in err.related() {
            match span_to_py(py, s, &rum_frontend) {
                Ok(o) => rel_vec.push(o),
                Err(e) => return e,
            }
        }
        let rel_tuple = match PyTuple::new(py, rel_vec) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let kwargs = PyDict::new(py);
        if let Err(e) = kwargs.set_item("related", rel_tuple) {
            return e;
        }
        match diag_cls.call(
            (err.code(), err.message(), span_obj, err.hint()),
            Some(&kwargs),
        ) {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    } else {
        let err_cls = match rum_errors.getattr("RumError") {
            Ok(c) => c,
            Err(e) => return e,
        };
        let kwargs = PyDict::new(py);
        if let Err(e) = kwargs.set_item("related", PyTuple::empty(py)) {
            return e;
        }
        match err_cls.call(
            (err.code(), err.message(), span_obj, err.hint()),
            Some(&kwargs),
        ) {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    }
}

fn exact_int_i64(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("bool is not a valid integer field"));
    }
    obj.extract::<i64>()
}

fn exact_int_u64(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("bool is not a valid integer field"));
    }
    obj.extract::<u64>()
}

fn exact_int_u32(obj: &Bound<'_, PyAny>) -> PyResult<u32> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("bool is not a valid integer field"));
    }
    obj.extract::<u32>()
}

fn span_to_py<'py>(
    _py: Python<'py>,
    span: &Span,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = frontend.getattr("Span")?;
    cls.call1((span.filename.as_str(), span.start, span.end))
}

fn span_from_py(obj: &Bound<'_, PyAny>) -> Result<Span, RumError> {
    let filename = obj
        .getattr("filename")
        .and_then(|v| v.extract::<String>())
        .unwrap_or_default();
    let start_obj = obj.getattr("start").ok();
    let end_obj = obj.getattr("end").ok();
    let (Some(so), Some(eo)) = (start_obj, end_obj) else {
        return Err(RumError::ir_violation(
            0,
            Span::new(filename, 0, 0),
            "invalid span",
        ));
    };
    let Ok(start) = exact_int_i64(&so) else {
        return Err(RumError::ir_violation(
            0,
            Span::new(filename, 0, 0),
            "span outside source",
        ));
    };
    let Ok(end) = exact_int_i64(&eo) else {
        return Err(RumError::ir_violation(
            0,
            Span::new(filename, 0, 0),
            "span outside source",
        ));
    };
    if start < 0 || end < 0 {
        return Err(RumError::ir_violation(
            0,
            Span::new(filename, 0, 0),
            "span outside source",
        ));
    }
    Ok(Span::new(filename, start as usize, end as usize))
}

fn type_to_py<'py>(
    py: Python<'py>,
    ty: &Type,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    enum Task<'a> {
        Visit(&'a Type),
        BuildFun,
    }
    let bool_obj = frontend.getattr("BOOL")?;
    let nat_obj = frontend.getattr("NAT")?;
    let type_cls = frontend.getattr("Type")?;

    let mut tasks = vec![Task::Visit(ty)];
    let mut vals: Vec<Bound<'py, PyAny>> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(t) => match t {
                Type::Bool => vals.push(bool_obj.clone()),
                Type::Nat => vals.push(nat_obj.clone()),
                Type::Vec(sz) => {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("size", *sz)?;
                    vals.push(type_cls.call(("Vec",), Some(&kwargs))?);
                }
                Type::Fun(a, r) => {
                    tasks.push(Task::BuildFun);
                    tasks.push(Task::Visit(r.as_ref()));
                    tasks.push(Task::Visit(a.as_ref()));
                }
            },
            Task::BuildFun => {
                let res = vals
                    .pop()
                    .ok_or_else(|| PyValueError::new_err("missing result type"))?;
                let arg = vals
                    .pop()
                    .ok_or_else(|| PyValueError::new_err("missing arg type"))?;
                vals.push(type_cls.call1(("Fun", arg, res))?);
            }
        }
    }
    vals.pop()
        .ok_or_else(|| PyValueError::new_err("missing converted type"))
}

fn type_from_py<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Type> {
    enum Task<'py> {
        Visit(Bound<'py, PyAny>),
        BuildFun,
    }
    let mut tasks = vec![Task::Visit(obj.clone())];
    let mut vals: Vec<Type> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(cur) => {
                let kind: String = cur.getattr("kind")?.extract()?;
                match kind.as_str() {
                    "Bool" => vals.push(Type::Bool),
                    "Nat" => vals.push(Type::Nat),
                    "Vec" => {
                        let sz = exact_int_u32(&cur.getattr("size")?)?;
                        vals.push(Type::Vec(sz));
                    }
                    "Fun" => {
                        let arg = cur.getattr("arg")?;
                        let res = cur.getattr("result")?;
                        if arg.is_none() || res.is_none() {
                            return Err(PyValueError::new_err("Fun needs arg and result"));
                        }
                        tasks.push(Task::BuildFun);
                        tasks.push(Task::Visit(res));
                        tasks.push(Task::Visit(arg));
                    }
                    other => {
                        return Err(PyValueError::new_err(format!("unknown type kind: {other}")))
                    }
                }
            }
            Task::BuildFun => {
                let res = vals
                    .pop()
                    .ok_or_else(|| PyValueError::new_err("missing result type"))?;
                let arg = vals
                    .pop()
                    .ok_or_else(|| PyValueError::new_err("missing arg type"))?;
                vals.push(Type::fun(arg, res));
            }
        }
    }
    vals.pop()
        .ok_or_else(|| PyValueError::new_err("missing type"))
}

fn expr_to_py<'py>(
    py: Python<'py>,
    expr: &Expr,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let expr_cls = frontend.getattr("Expr")?;
    enum Task<'a> {
        Visit(&'a Expr),
        Build(&'a Expr, usize),
    }
    let mut tasks = vec![Task::Visit(expr)];
    let mut vals: Vec<Bound<'py, PyAny>> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(e) => {
                tasks.push(Task::Build(e, e.children.len()));
                for child in e.children.iter().rev() {
                    tasks.push(Task::Visit(child));
                }
            }
            Task::Build(e, n) => {
                let start = vals.len() - n;
                let children = PyTuple::new(py, vals.drain(start..))?;
                let span = span_to_py(py, &e.span, frontend)?;
                let name = match &e.name {
                    Some(s) => s.as_str().into_pyobject(py)?.into_any(),
                    None => py.None().into_bound(py),
                };
                let param = match &e.param {
                    Some(t) => type_to_py(py, t, frontend)?,
                    None => py.None().into_bound(py),
                };
                let name_span = match &e.name_span {
                    Some(s) => span_to_py(py, s, frontend)?,
                    None => py.None().into_bound(py),
                };
                vals.push(expr_cls.call1((
                    e.kind.as_str(),
                    span,
                    name,
                    param,
                    children,
                    name_span,
                ))?);
            }
        }
    }
    vals.pop()
        .ok_or_else(|| PyValueError::new_err("missing converted expr"))
}

fn expr_from_py<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Expr> {
    struct Meta {
        kind: String,
        span: Span,
        name: Option<String>,
        param: Option<Type>,
        name_span: Option<Span>,
        count: usize,
    }
    enum Task<'py> {
        Visit(Bound<'py, PyAny>),
        Build(Meta),
    }
    let mut tasks = vec![Task::Visit(obj.clone())];
    let mut vals: Vec<Expr> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(cur) => {
                let kind: String = cur.getattr("kind")?.extract()?;
                let span = span_from_py(&cur.getattr("span")?)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let name_obj = cur.getattr("name")?;
                let name: Option<String> = if name_obj.is_none() {
                    None
                } else {
                    Some(name_obj.extract()?)
                };
                let param_obj = cur.getattr("param")?;
                let param: Option<Type> = if param_obj.is_none() {
                    None
                } else {
                    Some(type_from_py(&param_obj)?)
                };
                let ns_obj = cur.getattr("name_span")?;
                let name_span: Option<Span> = if ns_obj.is_none() {
                    None
                } else {
                    Some(span_from_py(&ns_obj).map_err(|e| PyValueError::new_err(e.to_string()))?)
                };
                let children_obj = cur.getattr("children")?;
                let children: Vec<Bound<'py, PyAny>> = children_obj.extract()?;
                let count = children.len();
                tasks.push(Task::Build(Meta {
                    kind,
                    span,
                    name,
                    param,
                    name_span,
                    count,
                }));
                for c in children.into_iter().rev() {
                    tasks.push(Task::Visit(c));
                }
            }
            Task::Build(m) => {
                let start = vals.len() - m.count;
                let children = vals.drain(start..).collect();
                vals.push(Expr {
                    kind: m.kind,
                    span: m.span,
                    name: m.name,
                    param: m.param,
                    children,
                    name_span: m.name_span,
                });
            }
        }
    }
    vals.pop()
        .ok_or_else(|| PyValueError::new_err("missing expr"))
}

fn hole_to_py<'py>(
    py: Python<'py>,
    h: &HoleSpec,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = frontend.getattr("HoleSpec")?;
    let in_t = type_to_py(py, &h.in_type, frontend)?;
    let out_t = type_to_py(py, &h.out_type, frontend)?;
    cls.call1((h.name.as_str(), in_t, out_t))
}

fn hole_from_py(obj: &Bound<'_, PyAny>) -> PyResult<HoleSpec> {
    let name: String = obj.getattr("name")?.extract()?;
    let in_type = type_from_py(&obj.getattr("in_type")?)?;
    let out_type = type_from_py(&obj.getattr("out_type")?)?;
    Ok(HoleSpec {
        name,
        in_type,
        out_type,
    })
}

fn program_to_py<'py>(
    py: Python<'py>,
    p: &Program,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let prog_cls = frontend.getattr("Program")?;
    let ext_cls = frontend.getattr("ExternDecl")?;
    let ty = type_to_py(py, &p.ty, frontend)?;
    let root = expr_to_py(py, &p.root, frontend)?;
    let span = span_to_py(py, &p.span, frontend)?;
    let type_span = span_to_py(py, &p.type_span, frontend)?;
    let mut exts = Vec::with_capacity(p.externs.len());
    for d in &p.externs {
        let dty = type_to_py(py, &d.ty, frontend)?;
        let dspan = span_to_py(py, &d.span, frontend)?;
        exts.push(ext_cls.call1((d.name.as_str(), dty, dspan))?);
    }
    prog_cls.call1((
        p.name.as_str(),
        ty,
        root,
        p.source.as_str(),
        p.filename.as_str(),
        span,
        type_span,
        PyTuple::new(py, exts)?,
    ))
}

fn program_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Program> {
    let name: String = obj.getattr("name")?.extract()?;
    let ty = type_from_py(&obj.getattr("ty")?)?;
    let root = expr_from_py(&obj.getattr("root")?)?;
    let source: String = obj.getattr("source")?.extract()?;
    let filename: String = obj.getattr("filename")?.extract()?;
    let span =
        span_from_py(&obj.getattr("span")?).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let type_span = span_from_py(&obj.getattr("type_span")?)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ext_list: Vec<Bound<'_, PyAny>> = obj.getattr("externs")?.extract()?;
    let mut externs = Vec::with_capacity(ext_list.len());
    for d in ext_list {
        let dname: String = d.getattr("name")?.extract()?;
        let dty = type_from_py(&d.getattr("ty")?)?;
        let dspan =
            span_from_py(&d.getattr("span")?).map_err(|e| PyValueError::new_err(e.to_string()))?;
        externs.push(ExternDecl {
            name: dname,
            ty: dty,
            span: dspan,
        });
    }
    Ok(Program {
        name,
        ty,
        root,
        source,
        filename,
        span,
        type_span,
        externs,
    })
}

fn typed_to_py<'py>(
    py: Python<'py>,
    p: &TypedProgram,
    frontend: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let node_cls = frontend.getattr("Node")?;
    let tp_cls = frontend.getattr("TypedProgram")?;

    let mut py_types: Vec<Bound<'py, PyAny>> = Vec::with_capacity(p.types.types().len());
    for t in p.types.types() {
        py_types.push(type_to_py(py, t, frontend)?);
    }
    let mut py_ctxs: Vec<Bound<'py, PyAny>> = Vec::with_capacity(p.contexts.ctxs().len());
    for c in p.contexts.ctxs() {
        py_ctxs.push(PyTuple::new(py, c.iter().copied())?.into_any());
    }

    let mut cache: HashMap<u32, Bound<'py, PyAny>> = HashMap::new();
    enum Task {
        Visit(NodeId),
        Build(NodeId),
    }
    let mut tasks = vec![Task::Visit(p.root)];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(nid) => {
                if cache.contains_key(&nid.0) {
                    continue;
                }
                tasks.push(Task::Build(nid));
                let node = &p.nodes[nid.0 as usize];
                for &c in node.children.iter().rev() {
                    if !cache.contains_key(&c.0) {
                        tasks.push(Task::Visit(c));
                    }
                }
            }
            Task::Build(nid) => {
                if cache.contains_key(&nid.0) {
                    continue;
                }
                let node = &p.nodes[nid.0 as usize];
                let mut child_objs = Vec::with_capacity(node.children.len());
                for c in &node.children {
                    if let Some(co) = cache.get(&c.0) {
                        child_objs.push(co.clone());
                    }
                }
                let children = PyTuple::new(py, child_objs)?;
                let span = span_to_py(py, &node.span, frontend)?;
                let binder = match node.binder {
                    Some(b) => b.into_pyobject(py)?.into_any(),
                    None => py.None().into_bound(py),
                };
                let name = match &node.name {
                    Some(s) => s.as_str().into_pyobject(py)?.into_any(),
                    None => py.None().into_bound(py),
                };
                let obj = node_cls.call1((
                    node.id.0,
                    node.kind.as_str(),
                    py_types[node.ty.0 as usize].clone(),
                    py_ctxs[node.ctx.0 as usize].clone(),
                    span,
                    binder,
                    name,
                    children,
                ))?;
                cache.insert(nid.0, obj);
            }
        }
    }

    let root_obj = cache
        .get(&p.root.0)
        .ok_or_else(|| PyValueError::new_err("missing root node"))?
        .clone();
    let root_ty = py_types[p.ty.0 as usize].clone();
    let types_tuple = PyTuple::new(py, py_types)?;
    let ctxs_tuple = PyTuple::new(py, py_ctxs)?;
    let shared_set = pyo3::types::PyFrozenSet::new(py, p.shared.iter().copied())?;
    let mut exts = Vec::with_capacity(p.externs.len());
    for h in &p.externs {
        exts.push(hole_to_py(py, h, frontend)?);
    }
    tp_cls.call1((
        p.name.as_str(),
        root_ty,
        root_obj,
        p.source.as_str(),
        p.filename.as_str(),
        types_tuple,
        ctxs_tuple,
        shared_set,
        PyTuple::new(py, exts)?,
    ))
}

fn validate_ctx_tuple(
    obj: &Bound<'_, PyAny>,
    node_id: u64,
    span: &Span,
) -> Result<Vec<u32>, RumError> {
    let items: Vec<Bound<'_, PyAny>> = obj.extract().map_err(|_| {
        RumError::ir_violation(
            node_id,
            span.clone(),
            "context is not a sorted set of in-scope binders",
        )
    })?;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let b = exact_int_u32(item).map_err(|_| {
            RumError::ir_violation(
                node_id,
                span.clone(),
                "context is not a sorted set of in-scope binders",
            )
        })?;
        if i > 0 && out[i - 1] >= b {
            return Err(RumError::ir_violation(
                node_id,
                span.clone(),
                "context is not a sorted set of in-scope binders",
            ));
        }
        out.push(b);
    }
    Ok(out)
}

fn typed_from_py(obj: &Bound<'_, PyAny>) -> Result<(TypedProgram, HashMap<u32, usize>), RumError> {
    let name: String = obj
        .getattr("name")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("invalid TypedProgram.name"))?;
    let root_ty = type_from_py(
        &obj.getattr("ty")
            .map_err(|_| RumError::lir_violation("missing TypedProgram.ty"))?,
    )
    .map_err(|e| RumError::lir_violation(e.to_string()))?;
    let source: String = obj
        .getattr("source")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("invalid TypedProgram.source"))?;
    let filename: String = obj
        .getattr("filename")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("invalid TypedProgram.filename"))?;
    let root_obj = obj
        .getattr("root")
        .map_err(|_| RumError::lir_violation("missing TypedProgram.root"))?;

    let mut externs = Vec::new();
    let ext_list: Vec<Bound<'_, PyAny>> = obj
        .getattr("externs")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::ir_violation(0, Span::new(&filename, 0, 0), "invalid externs"))?;
    for h in ext_list {
        let spec = hole_from_py(&h).map_err(|_| {
            RumError::ir_violation(
                0,
                Span::new(&filename, 0, 0),
                "invalid or duplicate extern declaration",
            )
        })?;
        externs.push(spec);
    }

    let mut types = TypeArena::new();
    let mut contexts = CtxArena::new();
    let mut nodes: Vec<TirNode> = Vec::new();
    let mut py_id_to_rust: HashMap<u64, NodeId> = HashMap::new();
    let mut py_id_to_ptr: HashMap<u64, usize> = HashMap::new();
    let mut ptr_to_rust: HashMap<usize, NodeId> = HashMap::new();
    let mut active_ptrs: HashSet<usize> = HashSet::new();

    struct PendingNode<'py> {
        obj: Bound<'py, PyAny>,
        ptr: usize,
        orig_id: u64,
        kind: TirKind,
        ty_id: rumc::TypeId,
        ctx_id: rumc::CtxId,
        span: Span,
        binder: Option<u32>,
        name: Option<String>,
        children: Vec<Bound<'py, PyAny>>,
    }

    enum Task<'py> {
        Visit(Bound<'py, PyAny>),
        Build(PendingNode<'py>),
    }

    let mut tasks = vec![Task::Visit(root_obj.clone())];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(cur) => {
                let ptr = cur.as_ptr() as usize;
                let span_obj = cur.getattr("span").map_err(|_| {
                    RumError::ir_violation(0, Span::new(&filename, 0, 0), "missing span")
                })?;
                let span = span_from_py(&span_obj)?;
                let id_obj = cur
                    .getattr("id")
                    .map_err(|_| RumError::ir_violation(0, span.clone(), "missing id"))?;
                let orig_id = exact_int_u64(&id_obj).map_err(|_| {
                    RumError::ir_violation(0, span.clone(), "invalid node id or cycle")
                })?;
                if active_ptrs.contains(&ptr) {
                    return Err(RumError::ir_violation(
                        orig_id,
                        span,
                        "invalid node id or cycle",
                    ));
                }
                if let Some(&prev_ptr) = py_id_to_ptr.get(&orig_id) {
                    if prev_ptr != ptr {
                        return Err(RumError::ir_violation(
                            orig_id,
                            span,
                            "different nodes share an id",
                        ));
                    }
                    continue;
                }
                let kind_str: String =
                    cur.getattr("kind").and_then(|v| v.extract()).map_err(|_| {
                        RumError::ir_violation(
                            orig_id,
                            span.clone(),
                            "unknown node kind or wrong arity",
                        )
                    })?;
                let kind = TirKind::parse(&kind_str).ok_or_else(|| {
                    RumError::ir_violation(
                        orig_id,
                        span.clone(),
                        "unknown node kind or wrong arity",
                    )
                })?;
                let ty =
                    type_from_py(&cur.getattr("ty").map_err(|_| {
                        RumError::ir_violation(orig_id, span.clone(), "invalid type")
                    })?)
                    .map_err(|_| RumError::ir_violation(orig_id, span.clone(), "invalid type"))?;
                let ctx_obj = cur
                    .getattr("ctx")
                    .map_err(|_| RumError::ir_violation(orig_id, span.clone(), "invalid ctx"))?;
                let ctx_vec = validate_ctx_tuple(&ctx_obj, orig_id, &span)?;
                let binder_obj = cur
                    .getattr("binder")
                    .map_err(|_| RumError::ir_violation(orig_id, span.clone(), "bad binder"))?;
                let binder =
                    if binder_obj.is_none() {
                        None
                    } else {
                        Some(exact_int_u32(&binder_obj).map_err(|_| {
                            RumError::ir_violation(orig_id, span.clone(), "bad binder")
                        })?)
                    };
                let name_obj = cur
                    .getattr("name")
                    .map_err(|_| RumError::ir_violation(orig_id, span.clone(), "bad name"))?;
                let node_name =
                    if name_obj.is_none() {
                        None
                    } else {
                        Some(name_obj.extract::<String>().map_err(|_| {
                            RumError::ir_violation(orig_id, span.clone(), "bad name")
                        })?)
                    };
                let children: Vec<Bound<'_, PyAny>> = cur
                    .getattr("children")
                    .and_then(|v| v.extract())
                    .map_err(|_| {
                        RumError::ir_violation(
                            orig_id,
                            span.clone(),
                            "unknown node kind or wrong arity",
                        )
                    })?;
                active_ptrs.insert(ptr);
                py_id_to_ptr.insert(orig_id, ptr);
                let ty_id = types.intern(ty);
                let ctx_id = contexts.intern_sorted(ctx_vec);
                for c in children.iter().rev() {
                    if let Ok(cid) = c.getattr("id").and_then(|v| exact_int_u64(&v)) {
                        if let Some(&prev_p) = py_id_to_ptr.get(&cid) {
                            if prev_p == (c.as_ptr() as usize) && active_ptrs.contains(&prev_p) {
                                return Err(RumError::ir_violation(
                                    cid,
                                    span,
                                    "invalid node id or cycle",
                                ));
                            }
                        }
                    }
                }
                let child_clones = children.clone();
                tasks.push(Task::Build(PendingNode {
                    obj: cur,
                    ptr,
                    orig_id,
                    kind,
                    ty_id,
                    ctx_id,
                    span,
                    binder,
                    name: node_name,
                    children,
                }));
                for c in child_clones.into_iter().rev() {
                    tasks.push(Task::Visit(c));
                }
            }
            Task::Build(p) => {
                active_ptrs.remove(&p.ptr);
                let mut child_ids = Vec::with_capacity(p.children.len());
                for c in &p.children {
                    let cptr = c.as_ptr() as usize;
                    let cid = ptr_to_rust.get(&cptr).copied().ok_or_else(|| {
                        RumError::ir_violation(
                            p.orig_id,
                            p.span.clone(),
                            "invalid node id or cycle",
                        )
                    })?;
                    child_ids.push(cid);
                }
                let nid = NodeId(nodes.len() as u32);
                nodes.push(TirNode {
                    id: nid,
                    kind: p.kind,
                    ty: p.ty_id,
                    ctx: p.ctx_id,
                    span: p.span,
                    binder: p.binder,
                    name: p.name,
                    children: child_ids,
                });
                ptr_to_rust.insert(p.ptr, nid);
                py_id_to_rust.insert(p.orig_id, nid);
                let _ = p.obj;
            }
        }
    }

    let root_id = ptr_to_rust
        .get(&(root_obj.as_ptr() as usize))
        .copied()
        .ok_or_else(|| RumError::ir_violation(0, Span::new(&filename, 0, 0), "missing root"))?;
    let root_ty_id = types.intern(root_ty);

    let shared_obj = obj.getattr("shared").ok();
    let mut shared = BTreeSet::new();
    if let Some(so) = shared_obj {
        let iter = so.try_iter().map_err(|_| {
            RumError::ir_violation(0, Span::new(&filename, 0, 0), "invalid shared set")
        })?;
        for item_res in iter {
            let item = item_res.map_err(|_| {
                RumError::ir_violation(0, Span::new(&filename, 0, 0), "invalid shared set")
            })?;
            let orig = exact_int_u64(&item).map_err(|_| {
                RumError::ir_violation(
                    0,
                    Span::new(&filename, 0, 0),
                    "shared node is not reachable",
                )
            })?;
            match py_id_to_rust.get(&orig) {
                Some(&rid) => {
                    shared.insert(rid.0);
                }
                None => {
                    return Err(RumError::ir_violation(
                        0,
                        Span::new(&filename, 0, 0),
                        "shared node is not reachable",
                    ));
                }
            }
        }
    }

    let orig_id_by_rust: HashMap<u32, usize> = py_id_to_rust
        .into_iter()
        .map(|(orig, rid)| (rid.0, orig as usize))
        .collect();

    Ok((
        TypedProgram {
            name,
            ty: root_ty_id,
            root: root_id,
            source,
            filename,
            types,
            contexts,
            nodes,
            shared,
            externs,
        },
        orig_id_by_rust,
    ))
}

fn slot_to_py<'py>(
    py: Python<'py>,
    s: &Slot,
    frontend: &Bound<'py, PyModule>,
    lir_mod: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = lir_mod.getattr("Slot")?;
    let ty = type_to_py(py, &s.ty, frontend)?;
    let shape = PyTuple::new(py, s.shape.iter().copied())?;
    cls.call1((s.name.as_str(), ty, shape))
}

fn slot_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Slot> {
    let name: String = obj.getattr("name")?.extract()?;
    let ty = type_from_py(&obj.getattr("ty")?)?;
    let shape_obj: Vec<Bound<'_, PyAny>> = obj.getattr("shape")?.extract()?;
    let mut shape = Vec::with_capacity(shape_obj.len());
    for d in &shape_obj {
        shape.push(exact_int_i64(d)?);
    }
    Ok(Slot { name, ty, shape })
}

fn buffer_to_py<'py>(
    py: Python<'py>,
    b: &Buffer,
    lir_mod: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = lir_mod.getattr("Buffer")?;
    let shape = PyTuple::new(py, b.shape.iter().copied())?;
    let mut entries = Vec::with_capacity(b.entries.len());
    for &(i, v) in &b.entries {
        entries.push(PyTuple::new(py, [i, v])?);
    }
    cls.call1((b.name.as_str(), shape, PyTuple::new(py, entries)?))
}

fn buffer_from_py(obj: &Bound<'_, PyAny>) -> Result<Buffer, RumError> {
    let name: String = obj
        .getattr("name")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("bad buffer metadata"))?;
    let shape_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("shape")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("bad buffer metadata"))?;
    let mut shape = Vec::with_capacity(shape_items.len());
    for d in &shape_items {
        shape.push(exact_int_i64(d).map_err(|_| RumError::lir_violation("bad buffer metadata"))?);
    }
    let entry_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("entries")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("bad sparse entries"))?;
    let mut entries = Vec::with_capacity(entry_items.len());
    for item in &entry_items {
        let pair: Vec<Bound<'_, PyAny>> = item
            .extract()
            .map_err(|_| RumError::lir_violation("bad sparse entries"))?;
        if pair.len() != 2 {
            return Err(RumError::lir_violation("bad sparse entries"));
        }
        let i =
            exact_int_u64(&pair[0]).map_err(|_| RumError::lir_violation("bad sparse entries"))?;
        let v =
            exact_int_u64(&pair[1]).map_err(|_| RumError::lir_violation("bad sparse entries"))?;
        entries.push((i, v));
    }
    Ok(Buffer {
        name,
        shape,
        entries,
    })
}

fn op_to_py<'py>(
    py: Python<'py>,
    root_op: &Op,
    frontend: &Bound<'py, PyModule>,
    lir_mod: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let op_cls = lir_mod.getattr("Op")?;
    let region_cls = lir_mod.getattr("Region")?;
    enum Task<'a> {
        VisitOp(&'a Op),
        BuildOp(&'a Op, usize),
        VisitRegion(&'a Region),
        BuildRegion(&'a Region, usize),
    }
    let mut tasks = vec![Task::VisitOp(root_op)];
    let mut vals: Vec<Bound<'py, PyAny>> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::VisitOp(op) => {
                tasks.push(Task::BuildOp(op, op.branches.len()));
                for b in op.branches.iter().rev() {
                    tasks.push(Task::VisitRegion(b));
                }
            }
            Task::BuildOp(op, nb) => {
                let start = vals.len() - nb;
                let branches: Vec<_> = vals.drain(start..).collect();
                let args = PyTuple::new(py, op.args.iter().copied())?;
                let shape = PyTuple::new(py, op.shape.iter().copied())?;
                let ty = match &op.ty {
                    Some(t) => type_to_py(py, t, frontend)?,
                    None => py.None().into_bound(py),
                };
                let cols = PyTuple::new(py, op.columns.iter().copied())?;
                let mut rows = Vec::with_capacity(op.rows.len());
                for r in &op.rows {
                    rows.push(PyTuple::new(py, r.iter().copied())?);
                }
                let items: [Bound<'py, PyAny>; 13] = [
                    op.tag.as_str().into_pyobject(py)?.into_any(),
                    args.into_any(),
                    shape.into_any(),
                    op.slot.into_pyobject(py)?.into_any(),
                    op.index.into_pyobject(py)?.into_any(),
                    op.buf.as_str().into_pyobject(py)?.into_any(),
                    op.spec.as_str().into_pyobject(py)?.into_any(),
                    ty,
                    PyTuple::new(py, branches)?.into_any(),
                    cols.into_any(),
                    PyTuple::new(py, rows)?.into_any(),
                    op.spine.into_pyobject(py)?.into_any(),
                    op.cycle.into_pyobject(py)?.into_any(),
                ];
                let tuple = PyTuple::new(py, items)?;
                vals.push(op_cls.call1(tuple)?);
            }
            Task::VisitRegion(r) => {
                tasks.push(Task::BuildRegion(r, r.plan.len()));
                for op in r.plan.iter().rev() {
                    tasks.push(Task::VisitOp(op));
                }
            }
            Task::BuildRegion(r, np) => {
                let start = vals.len() - np;
                let plan: Vec<_> = vals.drain(start..).collect();
                let mut params = Vec::with_capacity(r.params.len());
                for p in &r.params {
                    params.push(slot_to_py(py, p, frontend, lir_mod)?);
                }
                vals.push(region_cls.call1((
                    PyTuple::new(py, params)?,
                    PyTuple::new(py, plan)?,
                    r.result,
                ))?);
            }
        }
    }
    vals.pop()
        .ok_or_else(|| PyValueError::new_err("missing converted op"))
}

fn op_from_py(root_obj: &Bound<'_, PyAny>) -> Result<Op, RumError> {
    struct OpMeta {
        tag: String,
        args: Vec<i64>,
        shape: Vec<i64>,
        slot: i64,
        index: i64,
        buf: String,
        spec: String,
        ty: Option<Type>,
        columns: Vec<u64>,
        rows: Vec<Vec<u64>>,
        spine: i64,
        cycle: i64,
        num_branches: usize,
    }
    struct RegMeta {
        params: Vec<Slot>,
        result: i64,
        num_ops: usize,
    }
    enum Task<'py> {
        VisitOp(Bound<'py, PyAny>),
        BuildOp(OpMeta),
        VisitRegion(Bound<'py, PyAny>),
        BuildRegion(RegMeta),
    }
    enum Val {
        Op(Op),
        Region(Region),
    }
    let mut tasks = vec![Task::VisitOp(root_obj.clone())];
    let mut vals: Vec<Val> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::VisitOp(obj) => {
                let tag: String = obj
                    .getattr("tag")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("bad op tag"))?;
                let arg_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("args")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("bad reference"))?;
                let mut args = Vec::with_capacity(arg_items.len());
                for a in &arg_items {
                    args.push(
                        exact_int_i64(a).map_err(|_| RumError::lir_violation("bad reference"))?,
                    );
                }
                let shape_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("shape")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("bad shape"))?;
                let mut shape = Vec::with_capacity(shape_items.len());
                for d in &shape_items {
                    shape.push(exact_int_i64(d).map_err(|_| RumError::lir_violation("bad shape"))?);
                }
                let slot_err = if tag == "Hole" {
                    "bad hole index"
                } else {
                    "bad slot"
                };
                let slot = exact_int_i64(
                    &obj.getattr("slot")
                        .map_err(|_| RumError::lir_violation(slot_err))?,
                )
                .map_err(|_| RumError::lir_violation(slot_err))?;
                let index = exact_int_i64(
                    &obj.getattr("index")
                        .map_err(|_| RumError::lir_violation("bad index"))?,
                )
                .map_err(|_| RumError::lir_violation("bad index"))?;
                let buf: String = obj
                    .getattr("buf")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let spec: String = obj
                    .getattr("spec")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let ty_obj = obj
                    .getattr("ty")
                    .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let ty = if ty_obj.is_none() {
                    None
                } else {
                    Some(
                        type_from_py(&ty_obj)
                            .map_err(|_| RumError::lir_violation("bad op type"))?,
                    )
                };
                let branch_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("branches")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let col_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("columns")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("invalid static contraction"))?;
                let mut columns = Vec::with_capacity(col_items.len());
                for c in &col_items {
                    columns.push(
                        exact_int_u64(c)
                            .map_err(|_| RumError::lir_violation("invalid static contraction"))?,
                    );
                }
                let row_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("rows")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("invalid factored contraction axes"))?;
                let mut rows = Vec::with_capacity(row_items.len());
                for r in &row_items {
                    let v_items: Vec<Bound<'_, PyAny>> = r.extract().map_err(|_| {
                        RumError::lir_violation("invalid factored contraction axes")
                    })?;
                    let mut row = Vec::with_capacity(v_items.len());
                    for v in &v_items {
                        row.push(exact_int_u64(v).map_err(|_| {
                            RumError::lir_violation("invalid factored contraction axes")
                        })?);
                    }
                    rows.push(row);
                }
                let spine = exact_int_i64(
                    &obj.getattr("spine")
                        .map_err(|_| RumError::lir_violation("unexpected op metadata"))?,
                )
                .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let cycle = exact_int_i64(
                    &obj.getattr("cycle")
                        .map_err(|_| RumError::lir_violation("unexpected op metadata"))?,
                )
                .map_err(|_| RumError::lir_violation("unexpected op metadata"))?;
                let num_branches = branch_items.len();
                tasks.push(Task::BuildOp(OpMeta {
                    tag,
                    args,
                    shape,
                    slot,
                    index,
                    buf,
                    spec,
                    ty,
                    columns,
                    rows,
                    spine,
                    cycle,
                    num_branches,
                }));
                for b in branch_items.into_iter().rev() {
                    tasks.push(Task::VisitRegion(b));
                }
            }
            Task::BuildOp(m) => {
                let start = vals.len() - m.num_branches;
                let mut branches = Vec::with_capacity(m.num_branches);
                for v in vals.drain(start..) {
                    if let Val::Region(r) = v {
                        branches.push(r);
                    } else {
                        return Err(RumError::lir_violation("expected Region"));
                    }
                }
                vals.push(Val::Op(Op {
                    tag: m.tag,
                    args: m.args,
                    shape: m.shape,
                    slot: m.slot,
                    index: m.index,
                    buf: m.buf,
                    spec: m.spec,
                    ty: m.ty,
                    branches,
                    columns: m.columns,
                    rows: m.rows,
                    spine: m.spine,
                    cycle: m.cycle,
                }));
            }
            Task::VisitRegion(obj) => {
                let param_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("params")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("invalid region params"))?;
                let mut params = Vec::with_capacity(param_items.len());
                for p in &param_items {
                    params.push(
                        slot_from_py(p)
                            .map_err(|_| RumError::lir_violation("invalid region param"))?,
                    );
                }
                let plan_items: Vec<Bound<'_, PyAny>> = obj
                    .getattr("plan")
                    .and_then(|v| v.extract())
                    .map_err(|_| RumError::lir_violation("invalid region plan"))?;
                let result = exact_int_i64(
                    &obj.getattr("result")
                        .map_err(|_| RumError::lir_violation("invalid result reference"))?,
                )
                .map_err(|_| RumError::lir_violation("invalid result reference"))?;
                let num_ops = plan_items.len();
                tasks.push(Task::BuildRegion(RegMeta {
                    params,
                    result,
                    num_ops,
                }));
                for op in plan_items.into_iter().rev() {
                    tasks.push(Task::VisitOp(op));
                }
            }
            Task::BuildRegion(m) => {
                let start = vals.len() - m.num_ops;
                let mut plan = Vec::with_capacity(m.num_ops);
                for v in vals.drain(start..) {
                    if let Val::Op(o) = v {
                        plan.push(o);
                    } else {
                        return Err(RumError::lir_violation("expected Op"));
                    }
                }
                vals.push(Val::Region(Region {
                    params: m.params,
                    plan,
                    result: m.result,
                }));
            }
        }
    }
    match vals.pop() {
        Some(Val::Op(o)) => Ok(o),
        _ => Err(RumError::lir_violation("missing op")),
    }
}

fn layout_to_py<'py>(
    py: Python<'py>,
    l: &Layout,
    frontend: &Bound<'py, PyModule>,
    lir_mod: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = lir_mod.getattr("Layout")?;
    let mut inputs = Vec::with_capacity(l.inputs.len());
    for s in &l.inputs {
        inputs.push(slot_to_py(py, s, frontend, lir_mod)?);
    }
    let output = slot_to_py(py, &l.output, frontend, lir_mod)?;
    let mut buffers = Vec::with_capacity(l.buffers.len());
    for b in &l.buffers {
        buffers.push(buffer_to_py(py, b, lir_mod)?);
    }
    let mut plan = Vec::with_capacity(l.plan.len());
    for op in &l.plan {
        plan.push(op_to_py(py, op, frontend, lir_mod)?);
    }
    let mut holes = Vec::with_capacity(l.holes.len());
    for h in &l.holes {
        holes.push(hole_to_py(py, h, frontend)?);
    }
    let nat_sup = match l.nat_output_support {
        Some(n) => n.into_pyobject(py)?.into_any(),
        None => py.None().into_bound(py),
    };
    cls.call1((
        l.version,
        PyTuple::new(py, inputs)?,
        output,
        PyTuple::new(py, buffers)?,
        PyTuple::new(py, plan)?,
        PyTuple::new(py, holes)?,
        l.hash.as_str(),
        nat_sup,
    ))
}

fn layout_from_py(obj: &Bound<'_, PyAny>) -> Result<Layout, RumError> {
    let version = exact_int_u32(
        &obj.getattr("version")
            .map_err(|_| RumError::lir_violation("unknown layout"))?,
    )
    .map_err(|_| RumError::lir_violation("unknown layout"))?;
    let input_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("inputs")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("incorrect signature"))?;
    let mut inputs = Vec::with_capacity(input_items.len());
    for s in &input_items {
        inputs.push(slot_from_py(s).map_err(|_| RumError::lir_violation("incorrect signature"))?);
    }
    let output = slot_from_py(
        &obj.getattr("output")
            .map_err(|_| RumError::lir_violation("incorrect signature"))?,
    )
    .map_err(|_| RumError::lir_violation("incorrect signature"))?;
    let buf_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("buffers")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("bad buffer metadata"))?;
    let mut buffers = Vec::with_capacity(buf_items.len());
    for b in &buf_items {
        buffers.push(buffer_from_py(b)?);
    }
    let plan_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("plan")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("missing Output"))?;
    let mut plan = Vec::with_capacity(plan_items.len());
    for op in &plan_items {
        plan.push(op_from_py(op)?);
    }
    let hole_items: Vec<Bound<'_, PyAny>> = obj
        .getattr("holes")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("invalid or duplicate hole signature"))?;
    let mut holes = Vec::with_capacity(hole_items.len());
    for h in &hole_items {
        holes.push(
            hole_from_py(h)
                .map_err(|_| RumError::lir_violation("invalid or duplicate hole signature"))?,
        );
    }
    let hash: String = obj
        .getattr("hash")
        .and_then(|v| v.extract())
        .map_err(|_| RumError::lir_violation("content hash mismatch"))?;
    let nat_sup_obj = obj
        .getattr("nat_output_support")
        .map_err(|_| RumError::lir_violation("invalid layout"))?;
    let nat_output_support = if nat_sup_obj.is_none() {
        None
    } else {
        Some(exact_int_u64(&nat_sup_obj).map_err(|_| RumError::lir_violation("invalid layout"))?)
    };
    Ok(Layout {
        version,
        inputs,
        output,
        buffers,
        plan,
        holes,
        hash,
        nat_output_support,
    })
}

#[gen_stub_pyfunction]
#[pyfunction]
fn tir_kinds() -> Vec<&'static str> {
    rumc::tir_kinds()
}

#[gen_stub_pyfunction]
#[pyfunction]
fn is_identifier(word: &str) -> bool {
    rumc::lexer::is_identifier(word)
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (source, filename = "<input>"))]
fn parse<'py>(py: Python<'py>, source: &str, filename: &str) -> PyResult<Bound<'py, PyAny>> {
    let prog = rumc::parse(source, filename).map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    program_to_py(py, &prog, &frontend)
}

#[gen_stub_pyfunction]
#[pyfunction]
fn pretty_program<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<String> {
    if obj.hasattr("root")? && obj.hasattr("types")? {
        let (tp, _) = typed_from_py(obj).map_err(|e| rum_err_to_py(py, e))?;
        Ok(tp.pretty())
    } else {
        let prog = program_from_py(obj)?;
        Ok(rumc::pretty_program(&prog))
    }
}

#[gen_stub_pyfunction]
#[pyfunction]
fn check<'py>(py: Python<'py>, program: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let tp = if program.is_instance_of::<PyString>() {
        let src: String = program.extract()?;
        rumc::check_source(&src, "<input>").map_err(|e| rum_err_to_py(py, e))?
    } else {
        let ast = program_from_py(program)?;
        rumc::check(&ast).map_err(|e| rum_err_to_py(py, e))?
    };
    let frontend = py.import("rumc.frontend")?;
    typed_to_py(py, &tp, &frontend)
}

#[gen_stub_pyfunction]
#[pyfunction]
fn verify_tir<'py>(py: Python<'py>, program: &Bound<'py, PyAny>) -> PyResult<()> {
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    rumc::verify_tir(&tp).map_err(|e| rum_err_to_py(py, e))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn verify_tir_fragment<'py>(
    py: Python<'py>,
    program: &Bound<'py, PyAny>,
    root: &Bound<'py, PyAny>,
    ty: &Bound<'py, PyAny>,
    ctx: &Bound<'py, PyAny>,
    bindings: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let (tp, id_map) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let expected_ty = type_from_py(ty)?;
    let root_span = span_from_py(&root.getattr("span")?).map_err(|e| rum_err_to_py(py, e))?;
    let root_orig = exact_int_u64(&root.getattr("id")?)?;
    let root_id = id_map
        .iter()
        .find(|(_, &orig)| orig == root_orig as usize)
        .map(|(&rid, _)| NodeId(rid))
        .ok_or_else(|| {
            rum_err_to_py(
                py,
                RumError::ir_violation(root_orig, root_span.clone(), "root node not in program"),
            )
        })?;
    let ctx_vec =
        validate_ctx_tuple(ctx, root_orig, &root_span).map_err(|e| rum_err_to_py(py, e))?;
    let b_dict: &Bound<'_, PyDict> = bindings.cast()?;
    let mut b_map: BTreeMap<u32, (String, Type)> = BTreeMap::new();
    for (k, v) in b_dict.iter() {
        let bk = exact_int_u32(&k)?;
        let pair: Vec<Bound<'_, PyAny>> = v.extract()?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err("binding must be (name, type)"));
        }
        let bname: String = pair[0].extract()?;
        let bty = type_from_py(&pair[1])?;
        b_map.insert(bk, (bname, bty));
    }
    rumc::verify_tir_fragment(&tp, root_id, &expected_ty, &ctx_vec, &b_map)
        .map_err(|e| rum_err_to_py(py, e))
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (program, max_plan_ops = 1 << 20, max_dense_elems = 1 << 24, on_verify = None))]
fn normalize<'py>(
    py: Python<'py>,
    program: &Bound<'py, PyAny>,
    max_plan_ops: i64,
    max_dense_elems: i64,
    on_verify: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if max_plan_ops < 0 || max_dense_elems < 0 {
        return Err(PyValueError::new_err("budgets must be nonnegative"));
    }
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    let res = if let Some(callback) = on_verify {
        let mut hook = |snap: &TypedProgram,
                        root: NodeId,
                        expected_ty: &Type,
                        expected_ctx: &[u32],
                        bindings: &BTreeMap<u32, (String, Type)>|
         -> Result<(), RumError> {
            let mut single = snap.clone();
            single.root = root;
            single.ty = snap.nodes[root.0 as usize].ty;
            let py_snap = typed_to_py(py, &single, &frontend)
                .map_err(|e| RumError::lir_violation(e.to_string()))?;
            let py_root = py_snap
                .getattr("root")
                .map_err(|e| RumError::lir_violation(e.to_string()))?;
            let py_ty = type_to_py(py, expected_ty, &frontend)
                .map_err(|e| RumError::lir_violation(e.to_string()))?;
            let py_ctx = PyTuple::new(py, expected_ctx.iter().copied())
                .map_err(|e| RumError::lir_violation(e.to_string()))?;
            let py_b = PyDict::new(py);
            for (&b, (bn, bt)) in bindings {
                let pbt = type_to_py(py, bt, &frontend)
                    .map_err(|e| RumError::lir_violation(e.to_string()))?;
                py_b.set_item(b, (bn.as_str(), pbt))
                    .map_err(|e| RumError::lir_violation(e.to_string()))?;
            }
            callback
                .call1((py_snap, py_root, py_ty, py_ctx, py_b))
                .map_err(|e| RumError::lir_violation(e.to_string()))?;
            rumc::verify_tir_fragment(snap, root, expected_ty, expected_ctx, bindings)
        };
        rumc::normalize_with_hook(
            &tp,
            max_plan_ops as u64,
            max_dense_elems as u64,
            Some(&mut hook),
        )
    } else {
        rumc::normalize(&tp, max_plan_ops as u64, max_dense_elems as u64)
    };
    let out = res.map_err(|e| rum_err_to_py(py, e))?;
    typed_to_py(py, &out, &frontend)
}

#[gen_stub_pyfunction]
#[pyfunction]
fn expose_inputs<'py>(py: Python<'py>, program: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let out = rumc::expose_inputs(&tp).map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    typed_to_py(py, &out, &frontend)
}

#[gen_stub_pyfunction]
#[pyfunction]
fn multilinear_slots<'py>(py: Python<'py>, program: &Bound<'py, PyAny>) -> PyResult<IntTuple> {
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let slots = rumc::multilinear_slots(&tp).map_err(|e| rum_err_to_py(py, e))?;
    Ok(IntTuple(slots.into_iter().map(|i| i as i64).collect()))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn dim<'py>(py: Python<'py>, ty: &Bound<'py, PyAny>) -> PyResult<u64> {
    let t = type_from_py(ty)?;
    t.dim().map_err(|e| rum_err_to_py(py, e))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn shape<'py>(py: Python<'py>, ty: &Bound<'py, PyAny>) -> PyResult<IntTuple> {
    let t = type_from_py(ty)?;
    let s = t.shape().map_err(|e| rum_err_to_py(py, e))?;
    Ok(IntTuple(s))
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (program, max_dense_elems = 1 << 24, max_nat_support = 4096, max_plan_ops = 1 << 20, slack = 0))]
fn make_layout<'py>(
    py: Python<'py>,
    program: &Bound<'py, PyAny>,
    max_dense_elems: i64,
    max_nat_support: i64,
    max_plan_ops: i64,
    slack: i64,
) -> PyResult<Bound<'py, PyAny>> {
    if max_dense_elems < 0 || max_nat_support < 0 || max_plan_ops < 0 {
        return Err(PyValueError::new_err("budgets must be nonnegative"));
    }
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let cfg = LayoutConfig {
        max_dense_elems: max_dense_elems as u64,
        max_nat_support: max_nat_support as u64,
        max_plan_ops: max_plan_ops as u64,
        slack: if slack < 0 { 1 } else { slack as u32 },
    };
    let lay = rumc::make_layout(&tp, &cfg).map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    let lir_mod = py.import("rumc.lir")?;
    layout_to_py(py, &lay, &frontend, &lir_mod)
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (program, max_dense = 1 << 24, max_ops = 1 << 20, max_nat_support = 4096))]
fn lower_raw<'py>(
    py: Python<'py>,
    program: &Bound<'py, PyAny>,
    max_dense: i64,
    max_ops: i64,
    max_nat_support: i64,
) -> PyResult<Bound<'py, PyAny>> {
    if max_dense < 0 || max_ops < 0 || max_nat_support < 0 {
        return Err(PyValueError::new_err("budgets must be nonnegative"));
    }
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    let lay = rumc::lower_raw(
        &tp,
        max_dense as u64,
        max_ops as u64,
        max_nat_support as u64,
    )
    .map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    let lir_mod = py.import("rumc.lir")?;
    layout_to_py(py, &lay, &frontend, &lir_mod)
}

#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (raw, limit = 4096, dense = 1 << 24, max_ops = 1 << 20))]
fn finish_layout<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
    limit: i64,
    dense: i64,
    max_ops: i64,
) -> PyResult<Bound<'py, PyAny>> {
    if limit < 0 || dense < 0 || max_ops < 0 {
        return Err(PyValueError::new_err("budgets must be nonnegative"));
    }
    let lay = layout_from_py(raw).map_err(|e| rum_err_to_py(py, e))?;
    let out = rumc::finish(lay, limit as u64, dense as u64, max_ops as u64)
        .map_err(|e| rum_err_to_py(py, e))?;
    let frontend = py.import("rumc.frontend")?;
    let lir_mod = py.import("rumc.lir")?;
    layout_to_py(py, &out, &frontend, &lir_mod)
}

#[gen_stub_pyfunction]
#[pyfunction]
fn verify_lir<'py>(py: Python<'py>, layout: &Bound<'py, PyAny>) -> PyResult<()> {
    let lay = layout_from_py(layout).map_err(|e| rum_err_to_py(py, e))?;
    rumc::verify_lir(&lay).map_err(|e| rum_err_to_py(py, e))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn canonical<'py>(py: Python<'py>, layout: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let lay = layout_from_py(layout).map_err(|e| rum_err_to_py(py, e))?;
    let bytes = rumc::canonical(&lay).map_err(|e| rum_err_to_py(py, e))?;
    Ok(PyBytes::new(py, &bytes))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn show<'py>(py: Python<'py>, layout: &Bound<'py, PyAny>) -> PyResult<String> {
    let lay = layout_from_py(layout).map_err(|e| rum_err_to_py(py, e))?;
    Ok(rumc::show(&lay))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn tir_json<'py>(py: Python<'py>, program: &Bound<'py, PyAny>) -> PyResult<String> {
    let (tp, _) = typed_from_py(program).map_err(|e| rum_err_to_py(py, e))?;
    tp.to_json().map_err(|e| rum_err_to_py(py, e))
}

#[gen_stub_pyfunction]
#[pyfunction]
fn layout_json<'py>(py: Python<'py>, layout: &Bound<'py, PyAny>) -> PyResult<String> {
    let lay = layout_from_py(layout).map_err(|e| rum_err_to_py(py, e))?;
    lay.to_json().map_err(|e| rum_err_to_py(py, e))
}

pyo3_stub_gen::module_variable!("rumc._core", "RUM_IR_VERSION", u32);
pyo3_stub_gen::module_variable!("rumc._core", "__version__", String);

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RUM_IR_VERSION", RUM_IR_VERSION)?;
    m.add("__version__", PY_PACKAGE_VERSION)?;
    m.add_function(wrap_pyfunction!(tir_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(is_identifier, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(pretty_program, m)?)?;
    m.add_function(wrap_pyfunction!(check, m)?)?;
    m.add_function(wrap_pyfunction!(verify_tir, m)?)?;
    m.add_function(wrap_pyfunction!(verify_tir_fragment, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(expose_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(multilinear_slots, m)?)?;
    m.add_function(wrap_pyfunction!(dim, m)?)?;
    m.add_function(wrap_pyfunction!(shape, m)?)?;
    m.add_function(wrap_pyfunction!(make_layout, m)?)?;
    m.add_function(wrap_pyfunction!(lower_raw, m)?)?;
    m.add_function(wrap_pyfunction!(finish_layout, m)?)?;
    m.add_function(wrap_pyfunction!(verify_lir, m)?)?;
    m.add_function(wrap_pyfunction!(canonical, m)?)?;
    m.add_function(wrap_pyfunction!(show, m)?)?;
    m.add_function(wrap_pyfunction!(tir_json, m)?)?;
    m.add_function(wrap_pyfunction!(layout_json, m)?)?;
    Ok(())
}

define_stub_info_gatherer!(stub_info);

pub fn gather_stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let pyproject = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("pyproject.toml");
    pyo3_stub_gen::StubInfo::from_pyproject_toml(pyproject)
}
