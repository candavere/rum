use std::env;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_path = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    let stub = _core::gather_stub_info()?;
    if let Some(path) = out_path {
        let mut keys: Vec<_> = stub.modules.keys().cloned().collect();
        keys.sort();
        let module = stub
            .modules
            .get("rumc._core")
            .ok_or_else(|| format!("missing module rumc._core; found {keys:?}"))?;
        let mut text = module.to_string();
        if !text.ends_with('\n') {
            text.push('\n');
        }
        fs::write(path, text)?;
    } else {
        stub.generate()?;
    }
    Ok(())
}
