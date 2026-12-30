//! Whole scopes on a real device: what they leave behind, what they change (nothing), and
//! a device lost under them. Skipped without a wgpu adapter, and those that need a
//! measured time also on a device without timestamp queries.

use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::task::{Context, Waker};

use cubecl::profile::{Instant, TimingMethod};

use super::{Clock, LaunchGate};
use crate::resident::{block_on, open_native, DeviceTensor, Gpu};

fn any_gpu() -> Option<Gpu> {
    Some(crate::gpu_or_skip(open_native(), "the busy scope tests")?.with_own_health())
}

fn has_timestamps(g: &Gpu) -> bool {
    g.client().properties().timing_method == TimingMethod::Device
}

/// A device with timestamp queries, and a health record of its own to mark lost. A device
/// may lack them (GitHub's macOS runner does), and the test is then skipped by name;
/// `BFI_REQUIRE_TIMESTAMPS` is set where they are known to exist, so that losing them fails.
fn gpu() -> Option<Gpu> {
    let g = any_gpu()?;
    if has_timestamps(&g) {
        return Some(g);
    }
    assert!(std::env::var_os("BFI_REQUIRE_TIMESTAMPS").is_none(), "this device has no timestamp queries");
    crate::skip_test("this device has no timestamp queries");
    None
}

/// `g` as it is on a device without timestamp queries.
fn without_timestamps(mut g: Gpu) -> Gpu {
    g.gate = Arc::new(LaunchGate::new(Clock { epoch: Instant::now(), segment: 32, timestamps: false }));
    g
}

/// Reads a `Gpu` that is only marked lost too: the device itself still answers.
fn read(g: &Gpu, t: &DeviceTensor) -> Vec<f32> {
    block_on(g.with_own_health().read_f32(t)).expect("readback")
}

/// `a += 1`, `n` times: fewer than a segment stays held in an open scope.
fn count(g: &Gpu, a: &DeviceTensor, n: usize) {
    let one = g.upload_f32(&[1.0]);
    (0..n).for_each(|_| g.add_inplace(a, &one));
}

fn assert_reusable(g: &Gpu, case: &str) {
    assert!(!g.gate.is_open(), "{case}: the gate stayed open");
    let a = g.upload_f32(&[0.0]);
    let next = g.busy_scope();
    count(g, &a, 3);
    assert_eq!(read(g, &a), [3.0], "{case}");
    let busy = block_on(next.finish());
    assert_eq!(busy.is_some_and(|t| !t.is_zero()), has_timestamps(g), "{case}: the next scope measured {busy:?}");
}

#[test]
fn without_timestamps_busy_time_is_unavailable_never_zero() {
    let (Some(real), Some(bare)) = (any_gpu(), any_gpu().map(without_timestamps)) else { return };
    let measures = has_timestamps(&real);
    for (g, measures) in [(real, measures), (bare, false)] {
        for launches in [0, 1, 40] {
            let a = g.upload_f32(&[0.0]);
            let scope = g.busy_scope();
            count(&g, &a, launches);
            assert_eq!(read(&g, &a), [launches as f32]);
            let busy = block_on(scope.finish());
            assert_eq!(busy.is_some(), measures, "{launches} launches: {busy:?}");
        }
    }
}

#[test]
fn a_dropped_scope_loses_no_launch() {
    let Some(g) = any_gpu() else { return };
    let a = g.upload_f32(&[1.0, 2.0]);
    let scope = g.busy_scope();
    g.add_inplace(&a, &g.upload_f32(&[1.0, 1.0]));
    assert_eq!(g.gate.is_open(), has_timestamps(&g));
    drop(scope);
    assert!(!g.gate.is_open(), "dropping the scope closes the gate");
    assert_eq!(read(&g, &a), [2.0, 3.0]);
    assert_reusable(&g, "after a drop");
}

#[test]
fn a_cancelled_finish_loses_no_launch_and_frees_the_gate() {
    let Some(g) = gpu() else { return };
    for polled in [false, true] {
        let a = g.upload_f32(&[0.0]);
        let scope = g.busy_scope();
        count(&g, &a, 40);
        let mut finish = Box::pin(scope.finish());
        if polled {
            let _ = finish.as_mut().poll(&mut Context::from_waker(Waker::noop()));
        }
        drop(finish);
        assert_eq!(read(&g, &a), [40.0], "polled {polled}");
        assert_reusable(&g, "after a cancelled finish");
    }
}

/// A held launch that panics while the scope is dropped by another panic would abort the
/// process, and this test binary with it.
#[test]
fn regression_a_scope_dropped_by_a_panic_does_not_abort() {
    let Some(g) = gpu() else { return };
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _scope = g.busy_scope();
        g.launch(|_| panic!("a held launch"));
        panic!("the caller");
    }));
    assert_eq!(panicked.unwrap_err().downcast_ref::<&str>(), Some(&"the caller"));
    assert_reusable(&g, "after a panic");
}

fn lose(g: &Gpu) {
    g.health.mark_lost("Unknown: test".into());
}

/// Only the flag is set here, so the device still answers and shows no launch was lost.
#[test]
fn regression_a_device_lost_under_a_scope_is_none_and_loses_no_launch() {
    for (case, held) in [("held launches at finish", 3), ("the launch that fills a segment", 31)] {
        let Some(g) = gpu() else { return };
        let a = g.upload_f32(&[0.0]);
        let scope = g.busy_scope();
        count(&g, &a, held);
        lose(&g);
        count(&g, &a, 1);
        assert_eq!(block_on(scope.finish()), None, "{case}");
        assert_eq!(read(&g, &a), [held as f32 + 1.0], "{case}");
    }
    let Some(g) = gpu() else { return };
    let a = g.upload_f32(&[0.0]);
    let scope = g.busy_scope();
    count(&g, &a, 3);
    lose(&g);
    drop(scope);
    assert!(!g.gate.is_open());
    assert_eq!(read(&g, &a), [3.0], "dropped after the loss");
}

#[test]
fn regression_a_device_lost_while_finish_waits_is_none() {
    let Some(g) = gpu() else { return };
    let a = g.upload_f32(&vec![0.0; 1 << 20]);
    let b = g.upload_f32(&vec![1.0; 1 << 20]);
    let scope = g.busy_scope();
    (0..320).for_each(|_| g.add_inplace(&a, &b));
    let mut finish = Box::pin(scope.finish());
    let waited = finish.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending();
    lose(&g);
    if waited {
        assert_eq!(block_on(finish), None);
    }
    assert_eq!(read(&g, &a)[0], 320.0);
}

/// Until its timestamps are read, a segment keeps CubeCL's poll thread spinning.
#[test]
fn a_readback_leaves_no_timestamp_unread() {
    let Some(g) = gpu() else { return };
    let a = g.upload_f32(&[0.0]);
    assert!(g.gate.open());
    count(&g, &a, 100);
    // The mapping callbacks of one readback may still be running when it returns.
    for _ in 0..50 {
        read(&g, &a);
    }
    assert_eq!(g.gate.close(&g).expect("open").unread(), 0);
}

/// The kernels a decode step chains, their results read as raw values.
fn kernels(g: &Gpu) -> Vec<Vec<f32>> {
    let wave = |n: usize, s: f32| (0..n).map(|i| (i as f32 * 0.37 + s).sin()).collect::<Vec<f32>>();
    let (t, hq, hkv, d) = (3usize, 4usize, 2usize, 64usize);
    let bytes: Vec<u8> = wave(d * hq * d * hq, 0.1).iter().flat_map(|v| v.to_le_bytes()).collect();
    let dims = [(d * hq) as u64, (d * hq) as u64];
    let w = g.upload_weight("w", bfi_gguf::TYPE_F32, &dims, &bytes).expect("weight");
    let x = g.upload_f32(&wave(t * d * hq, 0.2));
    let q = g.matmul(&w, &x, t);
    let mut out = Vec::new();
    for f16 in [false, true] {
        let (k, v) = (g.empty_kv(8 * hkv * d, f16), g.empty_kv(8 * hkv * d, f16));
        g.write_kv(&g.upload_f32(&wave(2 * hkv * d, 0.3)), &k, 0, 2 * hkv * d);
        g.write_kv(&g.upload_f32(&wave(2 * hkv * d, 0.4)), &v, 0, 2 * hkv * d);
        g.write_kv(&g.upload_f32(&wave(t * hkv * d, 0.5)), &k, 2 * hkv * d, t * hkv * d);
        g.write_kv(&g.upload_f32(&wave(t * hkv * d, 0.6)), &v, 2 * hkv * d, t * hkv * d);
        let a = g.attention(&q, &k, &v, t, 2, hq, hkv, d);
        g.add_inplace(&a, &x);
        // Enough launches that segments are cut between dependent kernels.
        let mut y = g.matmul(&w, &a, t);
        for _ in 0..20 {
            y = g.rms_norm(&g.matmul(&w, &y, t), &g.upload_f32(&vec![1.0; d]), t * hq, d, 1e-6);
        }
        out.extend([read(g, &a), read(g, &y)]);
    }
    out
}

#[test]
fn kernels_compute_the_same_bits_with_a_scope_open() {
    let Some(g) = gpu() else { return };
    let plain = kernels(&g);
    assert!(plain.iter().flatten().all(|v| v.is_finite()));
    let scope = g.busy_scope();
    let timed = kernels(&g);
    assert!(block_on(scope.finish()).is_some_and(|t| !t.is_zero()));
    assert_eq!(timed, plain);
}

/// The held launch ran inside the next `checked` step, which took the blame for its error.
#[test]
fn regression_a_held_launchs_error_is_not_the_next_checked_steps() {
    let Some(g) = gpu() else { return };
    let a = g.upload_f32(&[0.0]);
    let scope = g.busy_scope();
    // A segment needs a kernel to have a duration.
    count(&g, &a, 1);
    let health = g.health.clone();
    g.launch(move |_| health.record("an earlier launch".into()));
    block_on(g.checked("upload", || g.upload_f32(&[1.0]))).expect("this step did nothing wrong");
    assert!(block_on(scope.finish()).is_some());
}

#[test]
fn regression_launches_a_given_up_step_left_held_are_never_enqueued() {
    // regression: they were enqueued when the scope closed, after the step's turn, and the
    // engine whose turn it was by then was told of their error.
    let Some(one) = gpu() else { return };
    let other = Gpu { health: one.health.clone(), ..open_native().expect("it just opened") };
    for (panics, finished) in [(true, true), (true, false), (false, true), (false, false)] {
        let case = format!("panics {panics}, finished {finished}");
        let a = one.upload_f32(&[0.0]);
        let scope = one.busy_scope();
        let hold = || {
            count(&one, &a, 2);
            let health = one.health.clone();
            one.launch(move |_| health.record("the given up step".into()));
        };
        if panics {
            let step = || {
                hold();
                panic!("a bug")
            };
            catch_unwind(AssertUnwindSafe(|| block_on(one.checked::<()>("upload", step)))).expect_err("the bug goes on");
        } else {
            // A cancelled step drops its turn and nothing else.
            let given_up = block_on(one.turn()).expect("the device is free");
            hold();
            drop(given_up);
        }
        let read_beside = block_on(other.read_step("forward", || -> Result<DeviceTensor, crate::resident::ResidentError> {
            if finished {
                assert_eq!(block_on(scope.finish()), None, "{case}: a partial time");
            } else {
                drop(scope);
            }
            Ok(other.upload_f32(&[1.0]))
        }));
        assert_eq!(read_beside.expect("this engine did nothing wrong"), [1.0], "{case}");
        assert_eq!(read(&one, &a), [0.0], "{case}: its work ran after its turn");
        assert_reusable(&one, &case);
    }
}

#[test]
fn a_given_up_step_that_left_nothing_held_keeps_the_busy_time() {
    let Some(g) = gpu() else { return };
    let a = g.upload_f32(&[0.0]);
    let scope = g.busy_scope();
    block_on(g.checked("upload", || count(&g, &a, 3))).expect("a step");
    drop(block_on(g.turn()).expect("the device is free"));
    assert!(block_on(scope.finish()).is_some_and(|t| !t.is_zero()));
    assert_eq!(read(&g, &a), [3.0]);
}

#[test]
fn regression_a_failed_checked_step_still_counts_towards_the_peak() {
    let Some(g) = any_gpu() else { return };
    let failed = block_on(g.checked("KV", || {
        let kv = g.empty_kv(1 << 20, false);
        g.health.record("out of memory".into());
        kv
    }));
    assert!(failed.is_err());
    assert!(g.memory().expect("sampled").peak_reserved_bytes >= 4 << 20);
}
