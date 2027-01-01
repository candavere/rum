use crate::diag::RumError;
use crate::lir::{Layout, Op, Region, Slot};
use serde_json::{json, Value};

pub fn encode_version_header(version: u32) -> [u8; 4] {
    version.to_le_bytes()
}

pub fn decode_version_header(bytes: [u8; 4]) -> u32 {
    u32::from_le_bytes(bytes)
}

pub fn encode_len_prefix(len: u64) -> [u8; 8] {
    len.to_le_bytes()
}

pub fn decode_len_prefix(bytes: [u8; 8]) -> u64 {
    u64::from_le_bytes(bytes)
}

pub fn encode_entry_pair(idx: u64, val: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    let ib = idx.to_le_bytes();
    let vb = val.to_le_bytes();
    out[..8].copy_from_slice(&ib);
    out[8..].copy_from_slice(&vb);
    out
}

pub fn decode_entry_pair(bytes: [u8; 16]) -> (u64, u64) {
    let mut ib = [0u8; 8];
    let mut vb = [0u8; 8];
    ib.copy_from_slice(&bytes[..8]);
    vb.copy_from_slice(&bytes[8..]);
    (u64::from_le_bytes(ib), u64::from_le_bytes(vb))
}

fn sig_json(slot: &Slot) -> Value {
    json!([slot.ty.to_string(), slot.shape])
}

fn flat_op_json(op: &Op) -> Value {
    let mut items = vec![
        json!(op.tag),
        json!(op.args),
        json!(op.shape),
        json!(op.slot),
        json!(op.index),
        json!(op.buf),
        json!(op.spec),
    ];
    let ty_str = match &op.ty {
        Some(t) => json!(t.to_string()),
        None => json!("None"),
    };
    match op.tag.as_str() {
        "Unfold" => {
            items.push(ty_str);
            items.push(json!(op.branches.len()));
            items.push(json!(op.cycle));
        }
        "ContractCaptured" | "ContractFactors" => {
            items.push(ty_str);
            items.push(json!(op.branches.len()));
            items.push(json!(op.rows));
            items.push(json!(op.spine));
        }
        "ContractStatic" => {
            items.push(ty_str);
            items.push(json!(op.branches.len()));
            items.push(json!(op.columns));
        }
        _ => {
            if op.ty.is_some() || !op.branches.is_empty() {
                items.push(ty_str);
                items.push(json!(op.branches.len()));
            }
        }
    }
    Value::Array(items)
}

fn encode_json(value: &Value) -> Result<Vec<u8>, RumError> {
    serde_json::to_vec(value)
        .map_err(|e| RumError::lir_violation(crate::diag::diag_msg!("json encode: {e}")))
}

fn nested_bytes(plan: &[Op]) -> Result<Vec<u8>, RumError> {
    enum Item<'a> {
        Branch(&'a Region),
        Patch(usize),
    }
    let mut stream: Vec<u8> = Vec::new();
    let mut todo: Vec<Item<'_>> = Vec::new();
    for op in plan.iter().rev() {
        for b in op.branches.iter().rev() {
            todo.push(Item::Branch(b));
        }
    }
    while let Some(item) = todo.pop() {
        match item {
            Item::Patch(offset) => {
                let len = (stream.len() - offset - 8) as u64;
                stream[offset..offset + 8].copy_from_slice(&encode_len_prefix(len));
            }
            Item::Branch(branch) => {
                let offset = stream.len();
                stream.extend_from_slice(&0u64.to_le_bytes());
                let params: Vec<Value> = branch.params.iter().map(sig_json).collect();
                let ops: Vec<Value> = branch.plan.iter().map(flat_op_json).collect();
                let payload = encode_json(&json!([params, ops, branch.result]))?;
                stream.extend_from_slice(&payload);
                todo.push(Item::Patch(offset));
                for op in branch.plan.iter().rev() {
                    for b in op.branches.iter().rev() {
                        todo.push(Item::Branch(b));
                    }
                }
            }
        }
    }
    Ok(stream)
}

pub fn canonical(layout: &Layout) -> Result<Vec<u8>, RumError> {
    let inputs: Vec<Value> = layout.inputs.iter().map(sig_json).collect();
    let output = sig_json(&layout.output);
    let buffers: Vec<Value> = layout
        .buffers
        .iter()
        .map(|b| json!([b.name, b.shape, b.entries]))
        .collect();
    let plan: Vec<Value> = layout.plan.iter().map(flat_op_json).collect();
    let holes: Vec<Value> = layout
        .holes
        .iter()
        .map(|h| json!([h.name, h.in_type.to_string(), h.out_type.to_string()]))
        .collect();
    let fields = json!([inputs, output, buffers, plan, holes]);
    let mut out = Vec::new();
    out.extend_from_slice(&encode_version_header(layout.version));
    out.extend_from_slice(&encode_json(&fields)?);
    out.extend_from_slice(&nested_bytes(&layout.plan)?);
    Ok(out)
}

pub fn layout_hash(layout: &Layout) -> Result<String, RumError> {
    let bytes = canonical(layout)?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_bytes(out, s.as_bytes());
}

fn push_i64_slice(out: &mut Vec<u8>, xs: &[i64]) {
    push_u32(out, xs.len() as u32);
    for &x in xs {
        push_i64(out, x);
    }
}

fn push_u64_slice(out: &mut Vec<u8>, xs: &[u64]) {
    push_u32(out, xs.len() as u32);
    for &x in xs {
        push_u64(out, x);
    }
}

fn push_type(out: &mut Vec<u8>, ty: &crate::types::Type) {
    use crate::types::Type;
    match ty {
        Type::Bool => {
            out.push(0);
            return;
        }
        Type::Nat => {
            out.push(1);
            return;
        }
        Type::Vec(n) => {
            out.push(2);
            push_u32(out, *n);
            return;
        }
        Type::Fun(_, _) => {}
    }
    let mut stack = Vec::with_capacity(8);
    stack.push(ty);
    while let Some(cur) = stack.pop() {
        match cur {
            Type::Bool => out.push(0),
            Type::Nat => out.push(1),
            Type::Vec(n) => {
                out.push(2);
                push_u32(out, *n);
            }
            Type::Fun(a, r) => {
                out.push(3);
                stack.push(r.as_ref());
                stack.push(a.as_ref());
            }
        }
    }
}

fn push_slot(out: &mut Vec<u8>, slot: &Slot) {
    push_str(out, &slot.name);
    push_type(out, &slot.ty);
    push_i64_slice(out, &slot.shape);
}

fn push_buffer(out: &mut Vec<u8>, buf: &crate::lir::Buffer) {
    push_str(out, &buf.name);
    push_i64_slice(out, &buf.shape);
    push_u32(out, buf.entries.len() as u32);
    for &(idx, val) in &buf.entries {
        out.extend_from_slice(&encode_entry_pair(idx, val));
    }
}

fn push_hole(out: &mut Vec<u8>, hole: &crate::ast::HoleSpec) {
    push_str(out, &hole.name);
    push_type(out, &hole.in_type);
    push_type(out, &hole.out_type);
}

fn push_op_header(out: &mut Vec<u8>, op: &Op) {
    push_str(out, &op.tag);
    push_i64_slice(out, &op.args);
    push_i64_slice(out, &op.shape);
    push_i64(out, op.slot);
    push_i64(out, op.index);
    push_str(out, &op.buf);
    push_str(out, &op.spec);
    match &op.ty {
        Some(ty) => {
            out.push(1);
            push_type(out, ty);
        }
        None => out.push(0),
    }
    push_u64_slice(out, &op.columns);
    push_u32(out, op.rows.len() as u32);
    for row in &op.rows {
        push_u64_slice(out, row);
    }
    push_i64(out, op.spine);
    push_i64(out, op.cycle);
    push_u32(out, op.branches.len() as u32);
}

fn push_plan(out: &mut Vec<u8>, plan: &[Op]) {
    enum Task<'a> {
        Op(&'a Op),
        Region(&'a Region),
    }
    push_u32(out, plan.len() as u32);
    let mut stack: Vec<Task<'_>> = plan.iter().rev().map(Task::Op).collect();
    while let Some(task) = stack.pop() {
        match task {
            Task::Op(op) => {
                push_op_header(out, op);
                for b in op.branches.iter().rev() {
                    stack.push(Task::Region(b));
                }
            }
            Task::Region(reg) => {
                push_u32(out, reg.params.len() as u32);
                for p in &reg.params {
                    push_slot(out, p);
                }
                push_i64(out, reg.result);
                push_u32(out, reg.plan.len() as u32);
                for sub in reg.plan.iter().rev() {
                    stack.push(Task::Op(sub));
                }
            }
        }
    }
}

/// Fixed-buffer writer/reader primitives shared by `encode_layout`/`decode_layout`
/// and bounded formal verification harnesses.
pub fn write_u32_into(buf: &mut [u8], pos: &mut usize, v: u32) -> bool {
    let Some(end) = pos.checked_add(4) else {
        return false;
    };
    let Some(dst) = buf.get_mut(*pos..end) else {
        return false;
    };
    dst.copy_from_slice(&v.to_le_bytes());
    *pos = end;
    true
}

pub fn read_u32_from(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let src = buf.get(*pos..end)?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(src);
    *pos = end;
    Some(u32::from_le_bytes(arr))
}

pub fn write_u64_into(buf: &mut [u8], pos: &mut usize, v: u64) -> bool {
    let Some(end) = pos.checked_add(8) else {
        return false;
    };
    let Some(dst) = buf.get_mut(*pos..end) else {
        return false;
    };
    dst.copy_from_slice(&v.to_le_bytes());
    *pos = end;
    true
}

pub fn read_u64_from(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let src = buf.get(*pos..end)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(src);
    *pos = end;
    Some(u64::from_le_bytes(arr))
}

pub fn write_i64_into(buf: &mut [u8], pos: &mut usize, v: i64) -> bool {
    let Some(end) = pos.checked_add(8) else {
        return false;
    };
    let Some(dst) = buf.get_mut(*pos..end) else {
        return false;
    };
    dst.copy_from_slice(&v.to_le_bytes());
    *pos = end;
    true
}

pub fn read_i64_from(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let end = pos.checked_add(8)?;
    let src = buf.get(*pos..end)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(src);
    *pos = end;
    Some(i64::from_le_bytes(arr))
}

pub fn write_bytes_into(buf: &mut [u8], pos: &mut usize, data: &[u8]) -> bool {
    if !write_u32_into(buf, pos, data.len() as u32) {
        return false;
    }
    let Some(end) = pos.checked_add(data.len()) else {
        return false;
    };
    let Some(dst) = buf.get_mut(*pos..end) else {
        return false;
    };
    dst.copy_from_slice(data);
    *pos = end;
    true
}

pub fn read_bytes_from<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = read_u32_from(buf, pos)? as usize;
    let end = pos.checked_add(len)?;
    let src = buf.get(*pos..end)?;
    *pos = end;
    Some(src)
}

pub fn write_nat_support_into(buf: &mut [u8], pos: &mut usize, sup: Option<u64>) -> bool {
    match sup {
        None => {
            let Some(slot) = buf.get_mut(*pos) else {
                return false;
            };
            *slot = 0;
            *pos += 1;
            true
        }
        Some(n) => {
            let Some(slot) = buf.get_mut(*pos) else {
                return false;
            };
            *slot = 1;
            *pos += 1;
            write_u64_into(buf, pos, n)
        }
    }
}

pub fn read_nat_support_from(buf: &[u8], pos: &mut usize) -> Option<Option<u64>> {
    let tag = *buf.get(*pos)?;
    *pos += 1;
    match tag {
        0 => Some(None),
        1 => Some(Some(read_u64_from(buf, pos)?)),
        _ => None,
    }
}

pub fn write_type_leaf_into(buf: &mut [u8], pos: &mut usize, tag: u8, vec_len: u32) -> bool {
    let Some(slot) = buf.get_mut(*pos) else {
        return false;
    };
    *slot = tag;
    *pos += 1;
    if tag == 2 {
        write_u32_into(buf, pos, vec_len)
    } else {
        tag <= 1
    }
}

pub fn read_type_leaf_from(buf: &[u8], pos: &mut usize) -> Option<(u8, u32)> {
    let tag = *buf.get(*pos)?;
    *pos += 1;
    match tag {
        0 | 1 => Some((tag, 0)),
        2 => Some((2, read_u32_from(buf, pos)?)),
        _ => None,
    }
}

fn encoded_type_len(ty: &crate::types::Type) -> usize {
    use crate::types::Type;
    match ty {
        Type::Bool | Type::Nat => 1,
        Type::Vec(_) => 5,
        Type::Fun(a, r) => match (a.as_ref(), r.as_ref()) {
            (Type::Bool | Type::Nat, Type::Bool | Type::Nat) => 3,
            (Type::Vec(_), Type::Bool | Type::Nat) | (Type::Bool | Type::Nat, Type::Vec(_)) => 7,
            (Type::Vec(_), Type::Vec(_)) => 11,
            _ => {
                let mut total = 0usize;
                let mut stack = vec![ty];
                while let Some(cur) = stack.pop() {
                    match cur {
                        Type::Bool | Type::Nat => total += 1,
                        Type::Vec(_) => total += 5,
                        Type::Fun(x, y) => {
                            total += 1;
                            stack.push(y.as_ref());
                            stack.push(x.as_ref());
                        }
                    }
                }
                total
            }
        },
    }
}

fn encoded_slot_len(slot: &Slot) -> usize {
    4 + slot.name.len() + encoded_type_len(&slot.ty) + 4 + slot.shape.len() * 8
}

fn encoded_buffer_len(buf: &crate::lir::Buffer) -> usize {
    4 + buf.name.len() + 4 + buf.shape.len() * 8 + 4 + buf.entries.len() * 16
}

fn encoded_hole_len(hole: &crate::ast::HoleSpec) -> usize {
    4 + hole.name.len() + encoded_type_len(&hole.in_type) + encoded_type_len(&hole.out_type)
}

fn encoded_op_header_len(op: &Op) -> usize {
    let ty_len = match &op.ty {
        Some(ty) => 1 + encoded_type_len(ty),
        None => 1,
    };
    let rows_len: usize = op.rows.iter().map(|r| 4 + r.len() * 8).sum();
    (4 + op.tag.len())
        + (4 + op.args.len() * 8)
        + (4 + op.shape.len() * 8)
        + 8 // slot
        + 8 // index
        + (4 + op.buf.len())
        + (4 + op.spec.len())
        + ty_len
        + (4 + op.columns.len() * 8)
        + (4 + rows_len)
        + 8 // spine
        + 8 // cycle
        + 4 // branches len
}

fn encoded_plan_len(plan: &[Op]) -> usize {
    enum Task<'a> {
        Op(&'a Op),
        Region(&'a Region),
    }
    let mut total = 4usize;
    let mut stack: Vec<Task<'_>> = plan.iter().map(Task::Op).collect();
    while let Some(task) = stack.pop() {
        match task {
            Task::Op(op) => {
                total += encoded_op_header_len(op);
                for b in &op.branches {
                    stack.push(Task::Region(b));
                }
            }
            Task::Region(reg) => {
                total += 4;
                for p in &reg.params {
                    total += encoded_slot_len(p);
                }
                total += 8 + 4;
                for sub in &reg.plan {
                    stack.push(Task::Op(sub));
                }
            }
        }
    }
    total
}

/// Compute the exact byte length produced by `encode_layout(layout)`.
pub fn encoded_layout_len(layout: &Layout) -> usize {
    let mut total = 4usize; // version
    total += 4; // inputs len
    for s in &layout.inputs {
        total += encoded_slot_len(s);
    }
    total += encoded_slot_len(&layout.output);
    total += 4; // buffers len
    for b in &layout.buffers {
        total += encoded_buffer_len(b);
    }
    total += encoded_plan_len(&layout.plan);
    total += 4; // holes len
    for h in &layout.holes {
        total += encoded_hole_len(h);
    }
    total += 4 + layout.hash.len();
    total += match layout.nat_output_support {
        Some(_) => 9,
        None => 1,
    };
    total
}

/// Encode every field of a `Layout` into a deterministic, length-prefixed binary wire format.
pub fn encode_layout(layout: &Layout) -> Vec<u8> {
    let exact = encoded_layout_len(layout);
    let mut out = Vec::with_capacity(exact);
    out.extend_from_slice(&encode_version_header(layout.version));
    push_u32(&mut out, layout.inputs.len() as u32);
    for s in &layout.inputs {
        push_slot(&mut out, s);
    }
    push_slot(&mut out, &layout.output);
    push_u32(&mut out, layout.buffers.len() as u32);
    for b in &layout.buffers {
        push_buffer(&mut out, b);
    }
    push_plan(&mut out, &layout.plan);
    push_u32(&mut out, layout.holes.len() as u32);
    for h in &layout.holes {
        push_hole(&mut out, h);
    }
    push_str(&mut out, &layout.hash);
    match layout.nat_output_support {
        Some(n) => {
            out.push(1);
            push_u64(&mut out, n);
        }
        None => out.push(0),
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], RumError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| RumError::lir_violation("layout wire overflow"))?;
        let chunk = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| RumError::lir_violation("truncated layout wire"))?;
        self.pos = end;
        Ok(chunk)
    }

    fn read_u8(&mut self) -> Result<u8, RumError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, RumError> {
        read_u32_from(self.bytes, &mut self.pos)
            .ok_or_else(|| RumError::lir_violation("truncated layout wire"))
    }

    fn read_u64(&mut self) -> Result<u64, RumError> {
        read_u64_from(self.bytes, &mut self.pos)
            .ok_or_else(|| RumError::lir_violation("truncated layout wire"))
    }

    fn read_i64(&mut self) -> Result<i64, RumError> {
        read_i64_from(self.bytes, &mut self.pos)
            .ok_or_else(|| RumError::lir_violation("truncated layout wire"))
    }

    fn read_str(&mut self) -> Result<String, RumError> {
        let raw = read_bytes_from(self.bytes, &mut self.pos)
            .ok_or_else(|| RumError::lir_violation("truncated layout wire"))?;
        if crate::lexer::is_all_ascii(raw) {
            // SAFETY: ASCII bytes are always valid UTF-8.
            let s = unsafe { std::str::from_utf8_unchecked(raw) };
            return Ok(s.to_string());
        }
        let s = std::str::from_utf8(raw)
            .map_err(|_| RumError::lir_violation("invalid utf8 in layout wire"))?;
        Ok(s.to_string())
    }

    fn read_i64_vec(&mut self) -> Result<Vec<i64>, RumError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len.min(64));
        for _ in 0..len {
            out.push(self.read_i64()?);
        }
        Ok(out)
    }

    fn read_u64_vec(&mut self) -> Result<Vec<u64>, RumError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len.min(64));
        for _ in 0..len {
            out.push(self.read_u64()?);
        }
        Ok(out)
    }

    fn read_type(&mut self) -> Result<crate::types::Type, RumError> {
        use crate::types::Type;
        match self.read_u8()? {
            0 => return Ok(Type::Bool),
            1 => return Ok(Type::Nat),
            2 => return Ok(Type::Vec(self.read_u32()?)),
            3 => {}
            _ => return Err(RumError::lir_violation("invalid type tag in layout wire")),
        }
        enum Frame {
            Read,
            BuildFun,
        }
        let mut tasks = Vec::with_capacity(8);
        tasks.push(Frame::BuildFun);
        tasks.push(Frame::Read);
        tasks.push(Frame::Read);
        let mut values: Vec<Type> = Vec::with_capacity(8);
        while let Some(task) = tasks.pop() {
            match task {
                Frame::Read => match self.read_u8()? {
                    0 => values.push(Type::Bool),
                    1 => values.push(Type::Nat),
                    2 => values.push(Type::Vec(self.read_u32()?)),
                    3 => {
                        tasks.push(Frame::BuildFun);
                        tasks.push(Frame::Read);
                        tasks.push(Frame::Read);
                    }
                    _ => return Err(RumError::lir_violation("invalid type tag in layout wire")),
                },
                Frame::BuildFun => {
                    let (Some(r), Some(a)) = (values.pop(), values.pop()) else {
                        return Err(RumError::lir_violation("type stack underflow"));
                    };
                    values.push(Type::fun(a, r));
                }
            }
        }
        values
            .pop()
            .ok_or_else(|| RumError::lir_violation("missing type in layout wire"))
    }

    fn read_slot(&mut self) -> Result<Slot, RumError> {
        Ok(Slot {
            name: self.read_str()?,
            ty: self.read_type()?,
            shape: self.read_i64_vec()?,
        })
    }

    fn read_buffer(&mut self) -> Result<crate::lir::Buffer, RumError> {
        let name = self.read_str()?;
        let shape = self.read_i64_vec()?;
        let len = self.read_u32()? as usize;
        let mut entries = Vec::with_capacity(len.min(64));
        for _ in 0..len {
            let raw = self.take(16)?;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(raw);
            entries.push(decode_entry_pair(arr));
        }
        Ok(crate::lir::Buffer {
            name,
            shape,
            entries,
        })
    }

    fn read_hole(&mut self) -> Result<crate::ast::HoleSpec, RumError> {
        Ok(crate::ast::HoleSpec {
            name: self.read_str()?,
            in_type: self.read_type()?,
            out_type: self.read_type()?,
        })
    }

    fn read_op_header(&mut self) -> Result<(Op, usize), RumError> {
        let tag = self.read_str()?;
        let args = self.read_i64_vec()?;
        let shape = self.read_i64_vec()?;
        let slot = self.read_i64()?;
        let index = self.read_i64()?;
        let buf = self.read_str()?;
        let spec = self.read_str()?;
        let ty = match self.read_u8()? {
            0 => None,
            1 => Some(self.read_type()?),
            _ => return Err(RumError::lir_violation("invalid opt tag in layout wire")),
        };
        let columns = self.read_u64_vec()?;
        let nrows = self.read_u32()? as usize;
        let mut rows = Vec::with_capacity(nrows.min(64));
        for _ in 0..nrows {
            rows.push(self.read_u64_vec()?);
        }
        let spine = self.read_i64()?;
        let cycle = self.read_i64()?;
        let nbranches = self.read_u32()? as usize;
        Ok((
            Op {
                tag,
                args,
                shape,
                slot,
                index,
                buf,
                spec,
                ty,
                branches: Vec::with_capacity(nbranches.min(16)),
                columns,
                rows,
                spine,
                cycle,
            },
            nbranches,
        ))
    }
}

fn decode_plan_full(r: &mut Reader<'_>) -> Result<Vec<Op>, RumError> {
    enum Frame {
        ReadOps(usize),
        FinishOp(Box<Op>, usize),
        ReadRegions(usize),
        FinishRegion(Vec<Slot>, i64, usize),
    }
    let root_len = r.read_u32()? as usize;
    let mut op_stack: Vec<Op> = Vec::with_capacity(root_len.min(64));
    let mut reg_stack: Vec<Region> = Vec::new();
    let mut tasks = vec![Frame::ReadOps(root_len)];
    while let Some(task) = tasks.pop() {
        // Pending frames come from consumed headers, not untrusted counts.
        debug_assert!(
            tasks.len() <= r.pos,
            "layout wire work exceeds consumed bytes"
        );
        match task {
            Frame::ReadOps(0) | Frame::ReadRegions(0) => {}
            Frame::ReadOps(remaining) => {
                tasks.push(Frame::ReadOps(remaining - 1));
                let (op, nb) = r.read_op_header()?;
                if nb == 0 {
                    op_stack.push(op);
                } else {
                    tasks.push(Frame::FinishOp(Box::new(op), nb));
                    tasks.push(Frame::ReadRegions(nb));
                }
            }
            Frame::FinishOp(mut op, nb) => {
                let start = reg_stack
                    .len()
                    .checked_sub(nb)
                    .ok_or_else(|| RumError::lir_violation("region stack underflow"))?;
                let branches: Vec<Region> = reg_stack.drain(start..).collect();
                op.branches = branches;
                op_stack.push(*op);
            }
            Frame::ReadRegions(remaining) => {
                tasks.push(Frame::ReadRegions(remaining - 1));
                let plen = r.read_u32()? as usize;
                let mut params = Vec::with_capacity(plen.min(64));
                for _ in 0..plen {
                    params.push(r.read_slot()?);
                }
                let result = r.read_i64()?;
                let sub_len = r.read_u32()? as usize;
                tasks.push(Frame::FinishRegion(params, result, sub_len));
                tasks.push(Frame::ReadOps(sub_len));
            }
            Frame::FinishRegion(params, result, sub_len) => {
                let start = op_stack
                    .len()
                    .checked_sub(sub_len)
                    .ok_or_else(|| RumError::lir_violation("op stack underflow"))?;
                let sub_plan: Vec<Op> = op_stack.drain(start..).collect();
                reg_stack.push(Region {
                    params,
                    plan: sub_plan,
                    result,
                });
            }
        }
    }
    if op_stack.len() != root_len {
        return Err(RumError::lir_violation("plan op count mismatch"));
    }
    Ok(op_stack)
}

/// Decode a `Layout` encoded by `encode_layout`, validating length and trailing bytes.
pub fn decode_layout(bytes: &[u8]) -> Result<Layout, RumError> {
    let mut r = Reader::new(bytes);
    let ver_raw = r.take(4)?;
    let mut ver_arr = [0u8; 4];
    ver_arr.copy_from_slice(ver_raw);
    let version = decode_version_header(ver_arr);

    let n_inputs = r.read_u32()? as usize;
    let mut inputs = Vec::with_capacity(n_inputs.min(64));
    for _ in 0..n_inputs {
        inputs.push(r.read_slot()?);
    }
    let output = r.read_slot()?;

    let n_bufs = r.read_u32()? as usize;
    let mut buffers = Vec::with_capacity(n_bufs.min(64));
    for _ in 0..n_bufs {
        buffers.push(r.read_buffer()?);
    }
    let plan = decode_plan_full(&mut r)?;
    let n_holes = r.read_u32()? as usize;
    let mut holes = Vec::with_capacity(n_holes.min(64));
    for _ in 0..n_holes {
        holes.push(r.read_hole()?);
    }
    let hash = r.read_str()?;
    let nat_output_support = read_nat_support_from(r.bytes, &mut r.pos)
        .ok_or_else(|| RumError::lir_violation("invalid nat support tag"))?;
    if r.pos != bytes.len() {
        return Err(RumError::lir_violation("trailing bytes in layout wire"));
    }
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
