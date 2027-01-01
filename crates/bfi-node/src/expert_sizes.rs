//! Answering `expertSizes(path, options)`: a header is read from disk, so on a thread of its own,
//! neither the JS thread nor one of libuv's few.

use std::panic::catch_unwind;

use bfi_core::panic_message;
use bfi_engine::{error, Kind, LoadOptions};
use serde_json::Value;

use crate::support;
use crate::thread::{report_on_thread, Events};

/// `asker` gets `done` with the sizes' JSON, `null` for a model without experts, or `error`.
pub fn ask(path: String, options: LoadOptions, asker: Events) {
    report_on_thread("bfi-sizes".into(), asker, move || sizes(&path, &options));
}

fn sizes(path: &str, options: &LoadOptions) -> Result<String, String> {
    let read = catch_unwind(|| bfi_engine::expert_sizes(path, options, &support::profile()))
        .unwrap_or_else(|panic| Err(error(Kind::Engine, format!("reading {path} panicked: {}", panic_message(&*panic)))));
    read.map(|sizes| sizes.unwrap_or(Value::Null).to_string()).map_err(|e| e.to_string())
}
