//! The interval arithmetic and the segmenting run without a GPU, against a fake client.
//! The last tests need a wgpu adapter and skip without one.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use cubecl::profile::ProfileTicks;
use parking_lot::Mutex;

use super::recorder::MAX_PENDING_SEGMENTS;
use super::union::BusyUnion;
use super::*;
use crate::resident::{block_on, open_native};

fn total(coarse: bool, spans: &[(u64, u64)]) -> Option<u64> {
    let mut u = BusyUnion::new(coarse);
    for &(start, end) in spans {
        u.add(Interval { start, end });
    }
    u.total()
}

#[test]
fn overlapping_and_nested_passes_count_once_and_gaps_not_at_all() {
    assert_eq!(total(false, &[]), Some(0));
    assert_eq!(total(false, &[(10, 20), (30, 45)]), Some(25));
    assert_eq!(total(false, &[(10, 20), (15, 30), (30, 40)]), Some(30));
    assert_eq!(total(false, &[(10, 100), (20, 30), (110, 120)]), Some(100));
}

#[test]
fn a_late_interval_is_exact_while_it_is_after_the_closed_time() {
    // (40, 50) opened first; the two earlier passes still land in the gap before it.
    assert_eq!(total(false, &[(1, 5), (40, 50), (10, 20), (30, 42)]), Some(4 + 10 + 20));
}

#[test]
fn an_unusable_timestamp_makes_the_total_absent_not_low() {
    for (why, spans) in [
        ("the clock ran backwards", vec![(10, 20), (40, 30)]),
        ("starts inside time already closed", vec![(10, 20), (30, 40), (50, 60), (5, 35)]),
        ("clamped to the epoch", vec![(0, 20)]),
        ("a query never written", vec![(10, 20), (30, 30)]),
        ("a stale query read twice", vec![(10, 20), (10, 20)]),
    ] {
        assert_eq!(total(false, &spans), None, "{why}");
        let mut later = spans;
        later.push((1000, 2000));
        assert_eq!(total(false, &later), None, "{why}: a later pass cannot repair it");
    }
}

#[test]
fn a_coarse_clock_may_read_a_short_pass_as_zero_but_not_the_whole_span() {
    assert_eq!(total(true, &[(100, 100), (100, 200), (200, 200)]), Some(100));
    assert_eq!(total(true, &[(100, 100), (200, 200)]), None);
}

/// A total missing most of its passes was reported as if it were whole.
#[test]
fn regression_a_coarse_clock_that_misses_many_runs_has_no_total() {
    let spans = |zeros: u64, seen: u64| {
        let at = |i: u64, len| (1000 * (i + 1), 1000 * (i + 1) + len);
        (0..zeros).map(|i| at(i, 0)).chain((zeros..zeros + seen).map(|i| at(i, 100))).collect::<Vec<_>>()
    };
    assert_eq!(total(true, &spans(1, 9)), Some(900), "one run in ten");
    assert_eq!(total(true, &spans(2, 9)), None);
    assert_eq!(total(true, &spans(50, 1)), None);
}

#[test]
fn ticks_convert_to_nanoseconds_since_the_epoch() {
    let epoch = Instant::now();
    let at = |ns| epoch + Duration::from_nanos(ns);
    let i = Interval::from_ticks(&ProfileTicks::from_start_end(at(1_500), at(4_000_000_123)), epoch);
    assert_eq!(i, Interval { start: 1_500, end: 4_000_000_123 });
    // Before the epoch clamps to 0, which the union refuses.
    let early = Interval::from_ticks(&ProfileTicks::from_start_end(epoch, at(9)), at(5));
    assert_eq!(early.start, 0);
}

/// Logs the launches it ran and the segments it timed; segment `n` takes 10 ns at `n * 100`.
#[derive(Default)]
struct Fake {
    ran: Mutex<Vec<u32>>,
    segments: Mutex<Vec<usize>>,
    /// Timestamps never arrive on their own (they resolve once awaited to the end).
    slow: bool,
    /// Else they arrive after this many polls.
    polls: usize,
    lost: AtomicBool,
    fail: Mutex<VecDeque<bool>>,
}

/// Pending on its first `left` polls.
struct Late {
    left: usize,
    at: Interval,
}

impl std::future::Future for Late {
    type Output = Option<Interval>;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Interval>> {
        if self.left == 0 {
            return std::task::Poll::Ready(Some(self.at));
        }
        self.left -= 1;
        cx.waker().wake_by_ref();
        std::task::Poll::Pending
    }
}

impl SegmentTimer for Fake {
    type Queue = Self;

    fn queue(&self) -> &Self {
        self
    }

    fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    fn time(&self, launches: Vec<Launch<Self>>, _: Instant) -> Result<Ticks, String> {
        let n = {
            let mut segments = self.segments.lock();
            segments.push(launches.len());
            segments.len() as u64
        };
        launches.into_iter().for_each(|launch| launch(self));
        if self.fail.lock().pop_front() == Some(true) {
            return Err("kernel would not compile".into());
        }
        let left = if self.slow { 3 * MAX_PENDING_SEGMENTS } else { self.polls };
        Ok(Box::pin(Late { left, at: Interval { start: n * 100, end: n * 100 + 10 } }))
    }
}

fn gate(segment: usize, timestamps: bool) -> Gate<Fake> {
    Gate::new(Clock { epoch: Instant::now(), segment, timestamps })
}

fn launch(gate: &Gate<Fake>, fake: &Fake, ids: std::ops::Range<u32>) {
    for id in ids {
        gate.launch(fake, move |c: &Fake| c.ran.lock().push(id));
    }
}

fn finish(gate: &Gate<Fake>, fake: &Fake) -> Option<Duration> {
    block_on(gate.close(fake).expect("a scope is open").total())
}

#[test]
fn a_closed_gate_launches_at_once_and_times_nothing() {
    let (g, f) = (gate(4, true), Fake::default());
    launch(&g, &f, 0..3);
    assert_eq!(*f.ran.lock(), [0, 1, 2]);
    assert!(f.segments.lock().is_empty(), "no profile call while no scope is open");
    assert!(g.close(&f).is_none());
}

#[test]
fn launches_run_in_order_in_segments_no_larger_than_one_pass() {
    let (g, f) = (gate(4, true), Fake::default());
    assert!(g.open());
    launch(&g, &f, 0..10);
    assert_eq!(*f.segments.lock(), [4, 4], "two launches are still held");
    g.settle(&f);
    launch(&g, &f, 10..11);
    assert_eq!(finish(&g, &f), Some(Duration::from_nanos(40)));
    assert_eq!(*f.segments.lock(), [4, 4, 2, 1]);
    assert_eq!(*f.ran.lock(), (0..11).collect::<Vec<_>>());
    launch(&g, &f, 11..12);
    assert_eq!(f.ran.lock().len(), 12, "closed again: launched at once");
}

#[test]
fn an_empty_scope_is_zero_and_no_timestamps_is_refused() {
    let f = Fake::default();
    let g = gate(4, true);
    assert!(g.open());
    assert!(!g.open(), "one scope at a time");
    assert_eq!(finish(&g, &f), Some(Duration::ZERO));
    assert!(!gate(4, false).open());
}

#[test]
fn late_timestamps_are_awaited_at_the_end_only() {
    let f = Fake { slow: true, ..Fake::default() };
    let g = gate(1, true);
    assert!(g.open());
    launch(&g, &f, 0..5);
    assert_eq!(finish(&g, &f), Some(Duration::from_nanos(50)));
}

#[test]
fn overflowing_the_unread_segments_is_none_and_loses_no_launch() {
    let f = Fake { slow: true, ..Fake::default() };
    let g = gate(1, true);
    let n = MAX_PENDING_SEGMENTS as u32 + 5;
    assert!(g.open());
    launch(&g, &f, 0..n);
    assert_eq!(f.segments.lock().len(), MAX_PENDING_SEGMENTS, "timing stops at the bound");
    assert_eq!(finish(&g, &f), None);
    assert_eq!(*f.ran.lock(), (0..n).collect::<Vec<_>>());
}

#[test]
fn a_long_span_whose_timestamps_arrive_never_overflows() {
    let (g, f) = (gate(1, true), Fake::default());
    let n = 3 * MAX_PENDING_SEGMENTS as u32;
    assert!(g.open());
    launch(&g, &f, 0..n);
    assert_eq!(finish(&g, &f), Some(Duration::from_nanos(10 * n as u64)));
}

#[test]
fn launches_from_a_second_thread_make_the_scope_unmeasured() {
    let (g, f) = (Arc::new(gate(1, true)), Arc::new(Fake::default()));
    assert!(g.open());
    launch(&g, &f, 0..1);
    let (g2, f2) = (g.clone(), f.clone());
    std::thread::spawn(move || launch(&g2, &f2, 1..2)).join().unwrap();
    assert_eq!(finish(&g, &f), None);
    assert_eq!(*f.ran.lock(), [0, 1]);
}

#[test]
fn a_device_error_in_a_segment_reaches_the_next_readback_once() {
    let f = Fake { fail: Mutex::new([true].into()), ..Fake::default() };
    let g = gate(2, true);
    assert!(g.open());
    launch(&g, &f, 0..3);
    assert_eq!(*f.ran.lock(), [0, 1, 2], "after an error launches are no longer held");
    assert_eq!(finish(&g, &f), None);
    assert_eq!(g.settle_checked(&f), Err("kernel would not compile".into()));
    assert_eq!(g.settle_checked(&f), Ok(()));
}

/// After a loss nothing is timed (CubeCL's timestamp readback would panic), whichever call
/// reaches the held launches first, and every launch still runs.
#[test]
fn regression_a_lost_device_is_never_timed_and_loses_no_launch() {
    let ends: [(&str, fn(&Gate<Fake>, &Fake)); 4] = [
        ("the launch that fills the segment", |g, f| launch(g, f, 3..4)),
        ("a readback", |g, f| g.settle(f)),
        ("finish", |g, f| assert_eq!(finish(g, f), None)),
        ("drop", |g, f| g.abandon(f)),
    ];
    for (case, end) in ends {
        let (g, f) = (gate(4, true), Fake::default());
        assert!(g.open());
        launch(&g, &f, 0..3);
        f.lost.store(true, Ordering::Relaxed);
        end(&g, &f);
        assert!(f.segments.lock().is_empty(), "{case}: timed on a lost device");
        assert_eq!(f.ran.lock()[..3], [0, 1, 2], "{case}");
        assert!(g.close(&f).is_none_or(|r| block_on(r.total()).is_none()), "{case}");
        assert!(!g.is_open(), "{case}");
    }
}

#[test]
fn an_abandoned_scope_runs_what_it_held_untimed_and_frees_the_gate() {
    let (g, f) = (gate(4, true), Fake::default());
    assert!(g.open());
    launch(&g, &f, 0..3);
    g.abandon(&f);
    assert_eq!(*f.ran.lock(), [0, 1, 2]);
    assert!(f.segments.lock().is_empty() && !g.is_open());
    assert!(g.open(), "the next scope can open");
}

/// Unread timestamps keep CubeCL's poll thread spinning, so a readback folds them.
#[test]
fn arrived_timestamps_are_folded_without_another_launch() {
    let f = Fake { polls: 2, ..Fake::default() };
    let g = gate(1, true);
    assert!(g.open());
    launch(&g, &f, 0..1);
    g.fold();
    let r = g.close(&f).unwrap();
    assert_eq!(r.unread(), 0);
    assert_eq!(block_on(r.total()), Some(Duration::from_nanos(10)));
}

/// Launches one qwen3 decode step makes with 28 layers (21 per layer, 4 around them).
const STEP: u32 = 28 * 21 + 4;

/// What timing costs per decode step, counted at three sizes. Off it makes no profile call
/// and holds nothing (a launch still clones the tensor handles it owns). On it makes one
/// per 32 launches; each creates three buffers of at most 16 bytes, reuses a pooled query
/// set, and adds one submit to the one CubeCL makes every 32 dispatches (cubecl-wgpu 0.10
/// `timings.rs`, `stream.rs`).
#[test]
fn cost_per_step_is_zero_when_off_and_flat_when_on() {
    for steps in [1usize, 10, 100] {
        let (g, f) = (gate(32, true), Fake::default());
        let decode = || {
            for _ in 0..steps {
                launch(&g, &f, 0..STEP);
                g.settle(&f);
            }
        };
        decode();
        assert_eq!(f.ran.lock().len(), steps * STEP as usize);
        assert_eq!(f.segments.lock().len(), 0, "off, {steps} steps");

        assert!(g.open());
        decode();
        let recorder = g.close(&f).unwrap();
        assert_eq!(f.segments.lock().len(), steps * STEP.div_ceil(32) as usize, "on, {steps} steps");
        assert_eq!(recorder.peak_unread, 0, "timestamps that arrived are not kept");
    }
}

fn gpu() -> Option<Gpu> {
    crate::gpu_or_skip(open_native(), "the busy scope tests")
}

/// More launches than one CubeCL pass holds, then a readback.
fn chain(g: &Gpu, n: usize) -> Vec<f32> {
    let a = g.upload_f32(&vec![1.0; 65_536]);
    let b = g.upload_f32(&vec![0.5; 65_536]);
    for _ in 0..n {
        g.add_inplace(&a, &b);
    }
    block_on(g.read_f32(&a)).expect("readback")
}

#[test]
fn a_real_device_reports_busy_time_and_the_same_results() {
    let Some(g) = gpu() else { return };
    let plain = chain(&g, 100);
    let wall = std::time::Instant::now();
    let scope = g.busy_scope();
    let refused = g.busy_scope();
    let timed = chain(&g, 100);
    assert_eq!(block_on(refused.finish()), None, "a second scope is refused");
    let busy = block_on(scope.finish());
    let wall = wall.elapsed();
    assert_eq!(timed, plain, "timing changes no result");
    assert_eq!(timed[0], 51.0);
    if g.client().properties().timing_method == TimingMethod::Device {
        let busy = busy.expect("this adapter has timestamp queries");
        assert!(!busy.is_zero() && busy <= wall, "busy {busy:?} of {wall:?}");
        eprintln!("busy {busy:?} of {wall:?}");
    } else {
        assert_eq!(busy, None);
    }
}

/// CubeCL times only the first pass of one `profile`; the scope must see every pass.
#[test]
fn regression_busy_time_grows_past_the_first_compute_pass() {
    let Some(g) = gpu() else { return };
    let measure = |n| {
        let scope = g.busy_scope();
        chain(&g, n);
        block_on(scope.finish())
    };
    measure(32);
    let (Some(one), Some(many)) = (measure(32), measure(32 * 16)) else { return };
    assert!(many > one * 4, "16 passes took {many:?}, one took {one:?}");
}

/// Unread readback buffers follow one decode step, not the length of the reply.
#[test]
fn unread_timestamps_do_not_grow_with_the_number_of_steps() {
    let Some(g) = gpu() else { return };
    let per_step = STEP.div_ceil(32) as usize;
    for steps in [1usize, 8, 64] {
        assert_eq!(g.gate.open(), g.client.properties().timing_method == TimingMethod::Device);
        for _ in 0..steps {
            chain(&g, STEP as usize);
        }
        let Some(recorder) = g.gate.close(&g) else { return };
        eprintln!("unread at once over {steps} steps: {}", recorder.peak_unread);
        assert!(recorder.peak_unread <= 3 * per_step, "{} after {steps} steps", recorder.peak_unread);
    }
}

#[test]
fn memory_follows_a_checked_allocation() {
    let Some(g) = gpu() else { return };
    assert_eq!(g.memory(), None, "nothing sampled yet");
    let kv = block_on(g.checked("KV", || g.empty_kv(1 << 20, false))).expect("4 MiB");
    let held = g.memory().expect("sampled");
    assert!(held.in_use_bytes >= 4 << 20, "{held:?}");
    assert!(held.reserved_bytes >= held.in_use_bytes && held.peak_reserved_bytes >= held.reserved_bytes);
    drop(kv);
    let freed = g.memory().expect("sampled");
    assert!(freed.in_use_bytes < held.in_use_bytes, "{freed:?} after {held:?}");
    assert!(freed.peak_reserved_bytes >= held.peak_reserved_bytes);
}
