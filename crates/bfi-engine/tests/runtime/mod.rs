//! `bfi-runtime`'s `Engine`, the one behind `bfi run` and `bfi serve`, on a toy file.

use std::path::Path;

use bfi_runtime::{ChatRequest, Engine, EngineOptions, SampleParams};

/// `gguf` as a file of its own called `name`, loaded as `BFI_BACKEND` = `backend` says
/// (`None`: unset). The variable is the process's: one caller at a time.
pub fn engine(backend: Option<&str>, name: &str, gguf: &[u8], options: EngineOptions) -> anyhow::Result<Engine> {
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.gguf"));
    std::fs::write(&file, gguf).unwrap();
    match backend {
        Some(name) => std::env::set_var("BFI_BACKEND", name),
        None => std::env::remove_var("BFI_BACKEND"),
    }
    Engine::load_with(&file, options)
}

/// What `engine` generates from for the chat request `request`: the prompt every host renders.
pub fn planned(engine: &Engine, request: &serde_json::Value) -> (String, SampleParams) {
    let request = ChatRequest::from_json(&request.to_string()).unwrap();
    let plan = request.plan(engine.tokenizer().model_chat_template()).unwrap();
    (plan.prompt, plan.params)
}
