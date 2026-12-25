//! What the tests in `test/` break on purpose (feature `test-hooks`, never shipped).

use std::sync::atomic::{AtomicBool, Ordering};

use napi_derive::napi;

static DROP_COMMAND: AtomicBool = AtomicBool::new(false);

/// Lose the process's GPU device, as a driver reset does.
#[napi(js_name = "testLoseDevice")]
pub fn lose_device() {
    if let Some(gpu) = bfi_core::resident::open_native() {
        gpu.destroy_device();
    }
}

/// The process's GPU device panics the next time it opens, and only then.
#[napi(js_name = "testPanicOnOpen")]
pub fn panic_on_open() {
    bfi_core::resident::panic_on_open();
}

/// The engine thread drops the next command unanswered.
#[napi(js_name = "testDropCommand")]
pub fn drop_command() {
    DROP_COMMAND.store(true, Ordering::SeqCst);
}

pub fn drops_command() -> bool {
    DROP_COMMAND.swap(false, Ordering::SeqCst)
}
