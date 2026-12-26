//! Waits on a device that is lost: by its flag, by a panic, by its limit.

use std::future::{pending, poll_fn};
use std::sync::mpsc::channel;
use std::thread;

use super::*;
use crate::panic_message;
use crate::resident::open_native;

const LONG: Duration = Duration::from_secs(60);

/// The answer of `f` run on its own thread, or a failure instead of a hung test.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = channel();
    thread::spawn(move || tx.send(f()));
    rx.recv_timeout(LONG).expect("the wait never ended")
}

fn outcome<T>(ended: Result<T, Stopped>) -> Result<T, String> {
    ended.map_err(|stopped| match stopped {
        Stopped::Lost(why) => format!("lost: {why}"),
        Stopped::Panicked(p) => format!("panicked: {}", panic_message(&*p)),
    })
}

/// Nothing polls these waits again but the loss: the re-poll interval is an hour.
#[test]
fn regression_a_loss_on_another_thread_ends_every_wait_nothing_else_wakes() {
    let health = DeviceHealth::default();
    let waiters: Vec<_> = (0..3)
        .map(|_| {
            let health = health.clone();
            thread::spawn(move || ends(move || outcome(block_on_every(60 * LONG, Watched::new(pending::<()>(), health)))))
        })
        .collect();
    while health.waiting() < 3 {
        thread::yield_now();
    }
    health.mark_lost("Unknown: reset".into());
    for w in waiters {
        assert_eq!(w.join().unwrap(), Err("lost: Unknown: reset".into()));
    }
}

#[test]
fn regression_a_wait_with_no_loss_signalled_ends_at_its_limit_and_loses_the_device() {
    let health = DeviceHealth::default();
    let theirs = health.clone();
    let ended = ends(move || {
        let mut wait = Watched::new(pending::<()>(), theirs);
        wait.limit = Duration::from_millis(20);
        outcome(block_on_every(Duration::from_millis(5), wait))
    });
    assert_eq!(ended, Err("lost: no answer for 0 s".into()));
    assert_eq!(health.lost().as_deref(), Some("no answer for 0 s"), "later calls are refused too");
}

/// A laptop that slept through a readback has not waited for it that long.
#[test]
fn a_gap_between_polls_counts_as_two_rechecks_at_most() {
    let mut wait = Watched::new(pending::<()>(), DeviceHealth::default());
    assert_eq!(wait.waited.look(Instant::now() + 60 * LONG), 2 * RECHECK);
}

#[test]
fn an_answer_or_a_panic_ends_the_wait_and_forgets_its_waker() {
    let health = DeviceHealth::default();
    let mut polls = 0;
    let third = poll_fn(|cx| {
        polls += 1;
        cx.waker().wake_by_ref();
        if polls < 3 { Poll::Pending } else { Poll::Ready(7) }
    });
    assert_eq!(outcome(block_on(Watched::new(third, health.clone()))), Ok(7));
    let panics = poll_fn(|_| -> Poll<()> { panic!("Failed to map buffer") });
    assert_eq!(outcome(block_on(Watched::new(panics, health.clone()))), Err("panicked: Failed to map buffer".into()));
    assert_eq!((health.waiting(), health.lost()), (0, None));
}

#[test]
fn the_first_reason_a_device_was_lost_stays() {
    let health = DeviceHealth::default();
    health.mark_lost("Unknown: reset".into());
    health.mark_lost("Destroyed: later".into());
    assert_eq!(health.lost().as_deref(), Some("Unknown: reset"));
}

fn gpu() -> Option<Gpu> {
    Some(crate::gpu_or_skip(open_native(), "the lost device tests")?.with_own_health())
}

fn escaped<T>(f: impl FnOnce() -> T) -> String {
    let panic = catch_unwind(AssertUnwindSafe(f)).err().expect("the panic goes on");
    panic_message(&*panic)
}

#[test]
fn a_panic_on_a_healthy_device_goes_on() {
    let Some(g) = gpu() else { return };
    let bug = || -> () { panic!("a bug") };
    assert_eq!(escaped(|| g.ask(bug)), "a bug");
    assert_eq!(escaped(|| block_on(g.wait(async { bug() }))), "a bug");
}

#[test]
fn regression_a_panic_on_a_lost_device_is_the_loss() {
    for waited in [false, true] {
        let Some(g) = gpu() else { return };
        // Reported while the call that noticed it panics.
        let lose = || -> () {
            g.health.mark_lost("Unknown: reset".into());
            panic!("Error in Device::poll");
        };
        let ended = if waited { block_on(g.wait(async { lose() })) } else { g.ask(lose) };
        assert!(matches!(ended, Err(ResidentError::DeviceLost(why)) if why == "Unknown: reset"));
    }
}

/// The driver tells wgpu half a second after the call that noticed the loss panicked.
#[test]
fn regression_a_loss_reported_well_after_the_panic_is_still_the_loss() {
    let Some(g) = gpu() else { return };
    let health = g.health.clone();
    let ended = g.ask(move || -> () {
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            health.mark_lost("Unknown: reset".into());
        });
        panic!("Error in Device::poll");
    });
    assert!(matches!(ended, Err(ResidentError::DeviceLost(why)) if why == "Unknown: reset"));
}

/// Out of memory is retried with a smaller KV cache, several times over: none of them may
/// wait as long as a panic does.
#[test]
fn an_ordinary_error_is_not_held_up_like_a_panic() {
    let Some(g) = gpu() else { return };
    let started = Instant::now();
    let error = g.lost_or(ResidentError::Allocation("too big".into()));
    assert!(matches!(error, ResidentError::Allocation(_)));
    assert!(started.elapsed() < Duration::from_millis(10) * LOOKS_AFTER_PANIC);
}

#[test]
fn regression_a_lost_device_refuses_every_call() {
    let Some(g) = gpu() else { return };
    let t = g.upload_f32(&[1.0]);
    g.health.mark_lost("Unknown: reset".into());
    let lost = |r: Result<(), ResidentError>| matches!(r, Err(ResidentError::DeviceLost(_)));
    assert!(lost(block_on(g.read_f32(&t)).map(drop)), "read_f32 never checked before it started");
    assert!(lost(block_on(g.drain())));
    assert!(lost(block_on(g.checked("upload", || ()))));
    assert!(!block_on(g.kv_fits(1024, 1)));
    assert_eq!(g.memory(), None);
}
