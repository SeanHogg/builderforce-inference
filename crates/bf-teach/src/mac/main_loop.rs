//! The macOS helper's main thread: a CFRunLoop that delivers the "keyboard layout changed"
//! notification, so the captured layout table follows a switch mid-session. The work the
//! helper does (the stdin protocol) runs on a worker thread through the shared
//! [`crate::serve_loop`]; when it ends, the loop stops and the process exits as before.

use super::layout;
use crate::serve_loop;
use core_foundation::base::CFIndex;
use core_foundation::dictionary::CFDictionaryRef;
use core_foundation::runloop::{kCFRunLoopDefaultMode, CFRunLoopGetMain, CFRunLoopRunInMode, CFRunLoopStop};
use core_foundation::string::CFStringRef;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type Raw = *mut c_void;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFNotificationCenterGetDistributedCenter() -> Raw;
    fn CFNotificationCenterAddObserver(
        center: Raw,
        observer: *const c_void,
        callback: extern "C" fn(Raw, Raw, CFStringRef, *const c_void, CFDictionaryRef),
        name: CFStringRef,
        object: *const c_void,
        suspension: CFIndex,
    );
    fn CFNotificationCenterRemoveObserver(center: Raw, observer: *const c_void, name: CFStringRef, object: *const c_void);
}

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    static kTISNotifySelectedKeyboardInputSourceChanged: CFStringRef;
}

/// CFNotificationSuspensionBehaviorDeliverImmediately.
const DELIVER_IMMEDIATELY: CFIndex = 4;
/// kCFRunLoopRunFinished: the mode had nothing to wait on, so the call returned at once.
const RUN_FINISHED: i32 = 1;
/// How long one run-loop turn may block before the worker's "done" flag is checked again —
/// the bound on how late the process notices a worker that ended before the loop ran.
const TURN: Duration = Duration::from_millis(500);
/// The exit code of a Rust program whose main thread panicked.
const PANIC_EXIT: i32 = 101;

static OBSERVER: u8 = 0;
static WATCHING: AtomicBool = AtomicBool::new(false);

fn observer() -> *const c_void {
    &OBSERVER as *const u8 as *const c_void
}

/// Delivered on the main thread's run loop: the layout switched, so capture it again. A
/// panic must not unwind into the run loop's C frames: it is caught and reported.
extern "C" fn layout_changed(_: Raw, _: Raw, _: CFStringRef, _: *const c_void, _: CFDictionaryRef) {
    if let Err(panic) = std::panic::catch_unwind(layout::capture_main_thread) {
        let what = panic.downcast_ref::<&str>().copied().or_else(|| panic.downcast_ref::<String>().map(String::as_str));
        eprintln!("bf-teach: re-capturing the keyboard layout failed: {}", what.unwrap_or("panic"));
    }
}

/// Re-capture the layout table whenever the selected input source changes. Main thread
/// only; registers once. The notification arrives while the main run loop runs.
pub(crate) fn watch_layout_changes() {
    if WATCHING.swap(true, Ordering::SeqCst) {
        return;
    }
    // SAFETY: the distributed center is a process-wide singleton, the name a framework
    // constant, and the observer a static address that outlives the registration.
    unsafe {
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDistributedCenter(),
            observer(),
            layout_changed,
            kTISNotifySelectedKeyboardInputSourceChanged,
            std::ptr::null(),
            DELIVER_IMMEDIATELY,
        );
    }
}

/// Stop re-capturing on layout changes (the counterpart of [`watch_layout_changes`]).
pub(crate) fn unwatch_layout_changes() {
    if !WATCHING.swap(false, Ordering::SeqCst) {
        return;
    }
    // SAFETY: removes the registration made above, with the same center, observer and name.
    unsafe {
        CFNotificationCenterRemoveObserver(
            CFNotificationCenterGetDistributedCenter(),
            observer(),
            kTISNotifySelectedKeyboardInputSourceChanged,
            std::ptr::null(),
        );
    }
}

/// Run the main thread's run loop for up to `secs`; true when it returned at once because
/// the mode had nothing to wait on.
fn run_loop_turn(secs: f64) -> bool {
    // SAFETY: running the current thread's run loop in the default mode.
    unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, secs, 0) == RUN_FINISHED }
}

/// Run the main thread's run loop for up to `secs` (tests use it to let a notification in).
pub(crate) fn pump(secs: f64) {
    run_loop_turn(secs);
}

/// One bounded turn of the main loop. A loop with no sources (the observer did not attach)
/// returns immediately; the rest of the turn is slept so it never spins a core.
fn turn() {
    let start = Instant::now();
    let finished_early = run_loop_turn(TURN.as_secs_f64());
    if let Some(rest) = serve_loop::idle_after(finished_early, TURN, start.elapsed()) {
        std::thread::sleep(rest);
    }
}

/// Run `work` on a worker thread while this (the main) thread runs its run loop, so the
/// layout notification is delivered; return when `work` returns. A worker panic has already
/// been printed by the panic hook on its thread; the process exits 101, as a panicking main
/// thread would, without printing it twice.
pub(crate) fn serve(work: impl FnOnce() + Send + 'static) {
    watch_layout_changes();
    // SAFETY: CFRunLoopGetMain and CFRunLoopStop may be called from any thread.
    let outcome = serve_loop::serve(work, turn, || unsafe { CFRunLoopStop(CFRunLoopGetMain()) });
    unwatch_layout_changes();
    if outcome.is_err() {
        std::process::exit(PANIC_EXIT);
    }
}
