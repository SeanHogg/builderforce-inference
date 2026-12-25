#![cfg(feature = "webgpu")]
#[path = "gate_common/mod.rs"]
mod common;

#[test]
fn on() {
    common::run("after-on", |g, decode| {
        let scope = g.busy_scope();
        decode();
        assert!(bfi_core::resident::block_on(scope.finish()).is_some());
    });
}
