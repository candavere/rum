use rumc::{Layout, TypedProgram};
use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
enum RumIrDocument {
    Layout(Layout),
    TypedProgram(TypedProgram),
}

fn main() {
    let schema = schema_for!(RumIrDocument);
    let json = serde_json::to_string_pretty(&schema).expect("serialize JSON schema");
    println!("{json}");
}
