//! A scope whose device is lost while CubeCL works on it: in the call that times a
//! segment, and while `finish` waits for the timestamps.

use std::panic::catch_unwind;
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::task::Poll;

use parking_lot::Mutex;

use super::*;
use crate::resident::health::DeviceHealth;
use crate::resident::{block_on, open_native};

/// Timing the second segment panics before its launches ran; the others' timestamps are in
/// at once, or never when `silent`.
#[derive(Default)]
struct Dying {
    ran: Mutex<u32>,
    timed: Mutex<u32>,
    silent: bool,
    health: DeviceHealth,
}

impl SegmentTimer for Dying {
    type Queue = Self;

    fn queue(&self) -> &Self {
        self
    }

    fn is_lost(&self) -> bool {
        self.health.is_lost()
    }

    fn time(&self, launches: Vec<Launch<Self>>, _: Instant) -> Result<Ticks, String> {
        let n = {
            let mut timed = self.timed.lock();
            *timed += 1;
            u64::from(*timed)
        };
        assert!(n != 2, "Error in Device::poll");
        launches.into_iter().for_each(|launch| launch(self));
        let at = Interval { start: n * 100, end: n * 100 + 10 };
        let silent = self.silent;
        let ticks = std::future::poll_fn(move |_| if silent { Poll::Pending } else { Poll::Ready(Some(at)) });
        let guarded = guarded(Box::pin(ticks), self.health.clone());
        Ok(Box::pin(async move { guarded.await.flatten() }))
    }
}

fn gate(segment: usize) -> Gate<Dying> {
    Gate::new(Clock { epoch: Instant::now(), segment, timestamps: true })
}

fn launch(gate: &Gate<Dying>, device: &Dying, n: usize) {
    for _ in 0..n {
        gate.launch(device, |d: &Dying| *d.ran.lock() += 1);
    }
}

/// The launches of the panicking segment are gone, so the segments around it must not be
/// totalled as if they were all.
#[test]
fn regression_a_panic_while_timing_that_the_caller_catches_leaves_no_partial_total() {
    let (g, d) = (gate(2), Dying::default());
    assert!(g.open());
    launch(&g, &d, 2);
    launch(&g, &d, 1);
    catch_unwind(AssertUnwindSafe(|| launch(&g, &d, 1))).expect_err("the second segment panics");
    launch(&g, &d, 2);
    assert_eq!(*d.ran.lock(), 4, "launches after the panic run, untimed");
    assert_eq!(*d.timed.lock(), 2);
    assert_eq!(block_on(g.close(&d).expect("a scope is open").total()), None);
    assert!(!g.is_open());
}

/// CubeCL panics on the caller when the work it times panics on its device thread: the loss
/// when the device is gone, a bug that goes on when it is not.
#[test]
fn regression_a_panic_in_cubecls_timing_call_is_the_loss_only_on_a_lost_device() {
    for lost in [true, false] {
        let Some(g) = crate::gpu_or_skip(open_native(), "the busy scope tests") else { return };
        let g = g.with_own_health();
        let health = g.health.clone();
        let dying: Launch<ResidentClient> = Box::new(move |_| {
            if lost {
                health.mark_lost("Unknown: reset".into());
            }
            panic!("Error in Device::poll");
        });
        let timed = catch_unwind(AssertUnwindSafe(|| g.time(vec![dying], Instant::now()).err()));
        match timed {
            Ok(error) => assert!(lost && error.is_some_and(|why| why.contains("Unknown: reset"))),
            Err(_) => assert!(!lost, "a lost device panicked"),
        }
    }
}

/// The loss comes from another thread while `finish` already waits, and nothing else would
/// ever wake it.
#[test]
fn regression_a_loss_while_finish_waits_wakes_it() {
    let d = Arc::new(Dying { silent: true, ..Dying::default() });
    let theirs = Arc::clone(&d);
    let (ended, end) = channel();
    std::thread::spawn(move || {
        let g = gate(2);
        assert!(g.open());
        launch(&g, &theirs, 2);
        let total = g.close(&theirs).expect("a scope is open").total();
        let _ = ended.send(block_on(total));
    });
    // Folding polled the timestamps once already; the wait registers as `finish` does.
    while d.health.waiting() == 0 {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(100));
    d.health.mark_lost("Unknown: reset".into());
    let total = end.recv_timeout(crate::resident::RECHECK / 2).expect("woken by the loss, not by a re-poll");
    assert_eq!(total, None);
}
