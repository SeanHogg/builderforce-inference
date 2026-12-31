//! Answering `expertSizes(path, options)`: a header is read from disk, so on a thread of its own,
//! neither the JS thread nor one of libuv's few.

use std::panic::catch_unwind;

use bfi_core::panic_message;
use bfi_engine::{error, Kind, LoadOptions};
use serde_json::Value;

use crate::support;
use crate::thread::{emit, Events};

/// `asker` gets `done` with the sizes' JSON, `null` for a model without experts, or `error`.
pub fn ask(path: String, options: LoadOptions, asker: Events) {
    let unread = asker.clone();
    let read = std::thread::Builder::new().name("bfi-sizes".into()).spawn(move || match sizes(&path, &options) {
        Ok(json) => emit(&asker, "done", json),
        Err(why) => emit(&asker, "error", why),
    });
    if let Err(e) = read {
        emit(&unread, "error", error(Kind::Engine, format!("could not start reading the model's file: {e}")).to_string());
    }
}

fn sizes(path: &str, options: &LoadOptions) -> Result<String, String> {
    let read = catch_unwind(|| bfi_engine::expert_sizes(path, options, &support::profile()))
        .unwrap_or_else(|panic| Err(error(Kind::Engine, format!("reading {path} panicked: {}", panic_message(&*panic)))));
    read.map(|sizes| sizes.unwrap_or(Value::Null).to_string()).map_err(|e| e.to_string())
}
