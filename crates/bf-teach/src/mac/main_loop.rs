//! The macOS helper's main thread: a CFRunLoop that delivers the "keyboard layout changed"
//! notification, so the captured layout table follows a switch mid-session. The work the
//! helper does (the stdin protocol) runs on a worker thread; when it ends, the loop stops
//! and the process exits as before.

use super::layout;
use core_foundation::base::CFIndex;
use core_foundation::dictionary::CFDictionaryRef;
use core_foundation::runloop::{kCFRunLoopDefaultMode, CFRunLoopGetMain, CFRunLoopRunInMode, CFRunLoopStop};
use core_foundation::string::CFStringRef;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::Once;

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
}

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    static kTISNotifySelectedKeyboardInputSourceChanged: CFStringRef;
}

/// CFNotificationSuspensionBehaviorDeliverImmediately.
const DELIVER_IMMEDIATELY: CFIndex = 4;
/// How long one run-loop turn may block before the worker's "done" flag is checked again —
/// the bound on how late the process notices a worker that ended before the loop ran.
const TURN_SECS: f64 = 0.5;

static OBSERVER: u8 = 0;
static WATCHING: Once = Once::new();

/// Delivered on the main thread's run loop: the layout switched, so capture it again.
extern "C" fn layout_changed(_: Raw, _: Raw, _: CFStringRef, _: *const c_void, _: CFDictionaryRef) {
    layout::capture_main_thread();
}

/// Re-capture the layout table whenever the selected input source changes. Main thread
/// only; registers once. The notification arrives while the main run loop runs.
pub(crate) fn watch_layout_changes() {
    WATCHING.call_once(|| {
        // SAFETY: the distributed center is a process-wide singleton, the name a framework
        // constant, and the observer a static address that outlives the registration.
        unsafe {
            CFNotificationCenterAddObserver(
                CFNotificationCenterGetDistributedCenter(),
                &OBSERVER as *const u8 as *const c_void,
                layout_changed,
                kTISNotifySelectedKeyboardInputSourceChanged,
                std::ptr::null(),
                DELIVER_IMMEDIATELY,
            );
        }
    });
}

/// Run the main thread's run loop for up to `secs` (tests use it to let a notification in).
pub(crate) fn pump(secs: f64) {
    // SAFETY: running the current thread's run loop in the default mode.
    unsafe {
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, secs, 0);
    }
}

/// Marks the worker finished and wakes the main loop — also when the worker panics.
struct Finished(Arc<AtomicBool>);

impl Drop for Finished {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
        // SAFETY: CFRunLoopGetMain and CFRunLoopStop may be called from any thread.
        unsafe { CFRunLoopStop(CFRunLoopGetMain()) }
    }
}

/// Run `work` on a worker thread while this (the main) thread runs its run loop, so the
/// layout notification is delivered; return when `work` returns, re-raising its panic.
pub(crate) fn serve(work: impl FnOnce() + Send + 'static) {
    watch_layout_changes();
    let done = Arc::new(AtomicBool::new(false));
    let finished = Finished(done.clone());
    let worker = std::thread::Builder::new().name("bf-teach-stdio".into()).spawn(move || {
        let _finished = finished;
        work();
    });
    let worker = match worker {
        Ok(w) => w,
        Err(e) => {
            eprintln!("bf-teach: could not start the protocol thread: {e}");
            return;
        }
    };
    // A stop that lands before the loop runs is not lost: each turn re-checks the flag.
    while !done.load(Ordering::SeqCst) {
        pump(TURN_SECS);
    }
    if let Err(panic) = worker.join() {
        std::panic::resume_unwind(panic);
    }
}

