//! What the tests in `test/` break on purpose (feature `test-hooks`, never shipped).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use napi_derive::napi;

static DROP_COMMAND: AtomicBool = AtomicBool::new(false);
static HOLD_PROBES: AtomicBool = AtomicBool::new(false);
static PROBES: AtomicU32 = AtomicU32::new(0);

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

/// Support probes wait, as for a slow driver, until this is called with `false`.
#[napi(js_name = "testHoldProbes")]
pub fn hold_probes(hold: bool) {
    HOLD_PROBES.store(hold, Ordering::SeqCst);
}

/// How many support probes this process has started.
#[napi(js_name = "testProbes")]
pub fn probes() -> u32 {
    PROBES.load(Ordering::SeqCst)
}

/// A probe starts. It is held for 30 s at most, so a failing test still ends.
pub fn probing() {
    PROBES.fetch_add(1, Ordering::SeqCst);
    for _ in 0..3000 {
        if !HOLD_PROBES.load(Ordering::SeqCst) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}
