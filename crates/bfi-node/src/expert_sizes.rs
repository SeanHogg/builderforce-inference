//! Answering `expertSizes(path, options)`: a header is read from disk, so on a thread of its own,
//! neither the JS thread nor one of libuv's few.

use bfi_engine::LoadOptions;
use serde_json::Value;

use crate::support;
use crate::thread::{catch_read, report_on_thread, Events};

/// `asker` gets `done` with the sizes' JSON, `null` for a model without experts, or `error`.
pub fn ask(path: String, options: LoadOptions, asker: Events) {
    report_on_thread("bfi-sizes".into(), asker, move || sizes(&path, &options));
}

fn sizes(path: &str, options: &LoadOptions) -> Result<String, String> {
    catch_read(path, || bfi_engine::expert_sizes(path, options, &support::profile()))
        .map(|sizes| sizes.unwrap_or(Value::Null).to_string())
}
