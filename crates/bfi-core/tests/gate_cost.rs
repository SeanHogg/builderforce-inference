#![cfg(feature = "webgpu")]
#[path = "gate_common/mod.rs"]
mod common;

#[test]
fn off() {
    common::run(&std::env::var("COST_LABEL").unwrap_or_default(), |_, decode| decode());
}
