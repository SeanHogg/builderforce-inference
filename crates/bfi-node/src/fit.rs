//! Answering `fit(path, options)`: a header is read from disk, so on a thread of its own,
//! neither the JS thread nor one of libuv's few (as `expertSizes` does).

use bfi_engine::LoadOptions;

use crate::support;
use crate::thread::{catch_read, report_on_thread, Events};

/// `asker` gets `done` with the report's JSON (`BfiFitReport`), or `error`.
pub fn ask(path: String, options: LoadOptions, asker: Events) {
    report_on_thread("bfi-fit".into(), asker, move || report(&path, &options));
}

fn report(path: &str, options: &LoadOptions) -> Result<String, String> {
    catch_read(path, || bfi_engine::fit(path, options, &support::profile())).map(|report| report.to_string())
}
