//! The line for the device, without one; then two engines on one device.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver};
use std::thread;
use std::time::Duration;

use super::*;
use crate::resident::health::DeviceHealth;
use crate::resident::raised::Raised;
use crate::resident::{block_on, open_native, DeviceTensor};

const LONG: Duration = Duration::from_secs(60);

fn poll(queued: &mut Queued) -> Option<Turn> {
    match Pin::new(queued).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(turn) => Some(turn),
        Poll::Pending => None,
    }
}

#[test]
fn turns_are_given_in_the_order_they_were_asked_for() {
    let turns = Turns::default();
    let first = turns.take_free().expect("nobody has it");
    assert!(turns.take_free().is_none());
    let (mut second, mut third) = (turns.queue(), turns.queue());
    assert_eq!((second.ahead, third.ahead), (1, 2));
    assert!(poll(&mut second).is_none() && poll(&mut third).is_none());
    drop(first);
    assert!(turns.take_free().is_none(), "whoever just had it waits behind the others");
    assert!(poll(&mut third).is_none(), "not its turn");
    let turn = poll(&mut second).expect("its turn");
    assert!(poll(&mut third).is_none());
    drop(turn);
    drop(poll(&mut third).expect("its turn"));
    assert!(turns.take_free().is_some(), "free again");
}

#[test]
fn a_wait_that_is_given_up_lets_the_next_one_go() {
    let turns = Turns::default();
    let first = turns.take_free().unwrap();
    let (gone, theirs) = (turns.queue(), turns.queue());
    let waiter = thread::spawn(move || drop(block_on(theirs)));
    drop(first);
    // It was woken, and never takes its turn.
    drop(gone);
    waiter.join().unwrap();
    assert!(turns.take_free().is_some());
}

#[test]
fn a_panic_during_a_turn_ends_it() {
    let turns = Turns::default();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _turn = turns.take_free().unwrap();
        panic!("a kernel launch");
    }));
    assert!(panicked.is_err() && turns.take_free().is_some());
}

#[test]
fn a_lost_device_ends_the_wait_for_a_turn() {
    let health = DeviceHealth::default();
    let _held = health.turns.take_free().unwrap();
    let (tx, ended) = channel();
    let (theirs, queued) = (health.clone(), health.turns.queue());
    thread::spawn(move || tx.send(block_on(Watched::within(LONG, queued, theirs)).is_err()));
    while health.waiting() == 0 {
        thread::yield_now();
    }
    health.mark_lost("Unknown: reset".into());
    assert!(ended.recv_timeout(LONG).expect("the wait never ended"));
}

/// Two engines' views of the process's device, which share its errors as two engines do.
fn two_engines() -> Option<(Gpu, Gpu)> {
    let one = crate::gpu_or_skip(open_native(), "the two engines tests")?.with_own_health();
    let other = Gpu { health: one.health.clone(), ..open_native()? };
    Some((one, other))
}

fn out_of_memory() -> Raised {
    wgpu::Error::OutOfMemory { source: "another engine's".into() }.into()
}

/// One step of `gpu` on a thread of its own that runs out of memory at once and takes a while
/// to end. Returns once it has: what the step will answer.
fn starve(gpu: Gpu, step: fn(&Gpu, &dyn Fn()) -> Result<(), ResidentError>) -> Receiver<Result<(), ResidentError>> {
    let (raised, begun) = channel();
    let (tx, ended) = channel();
    thread::spawn(move || {
        let full = || {
            gpu.health.record(out_of_memory());
            raised.send(()).unwrap();
            thread::sleep(Duration::from_millis(100));
        };
        tx.send(step(&gpu, &full))
    });
    begun.recv_timeout(LONG).expect("the step began");
    ended
}

/// Every way to run a step.
const STEPS: [fn(&Gpu, &dyn Fn()) -> Result<(), ResidentError>; 3] = [
    |gpu, during| block_on(gpu.checked("KV cache", during)),
    |gpu, during| {
        let step = || -> Result<DeviceTensor, ResidentError> {
            during();
            Ok(gpu.upload_f32(&[1.0]))
        };
        block_on(gpu.read_step("forward", step)).map(|read| assert_eq!(read, [1.0]))
    },
    |gpu, during| {
        let step = || -> Result<(), ResidentError> {
            during();
            Ok(())
        };
        block_on(gpu.drain_step("prefill", step))
    },
];

#[test]
fn regression_an_engine_out_of_memory_is_told_so_and_not_the_one_beside_it() {
    // regression: the device keeps one error for all of them. Whoever looked first took it, and
    // the engine without memory went on with a cache that did not exist.
    let Some((one, other)) = two_engines() else { return };
    for theirs in STEPS {
        for ours in STEPS {
            let ended = starve(other.clone(), theirs);
            ours(&one, &|| ()).expect("this engine did nothing wrong");
            let ended = ended.recv_timeout(LONG).expect("it ended");
            assert!(matches!(ended, Err(ResidentError::OutOfMemory(_))), "{ended:?}");
            theirs(&other, &|| ()).expect("the next step");
        }
    }
}

/// `raise` on CubeCL's device thread a while after this returned, as an allocation there raises
/// its error after `empty` returned. What is enqueued from now on runs after it.
fn raise_late(gpu: &Gpu, raise: fn(&DeviceHealth)) {
    let gpu = gpu.clone();
    let (started, begun) = channel();
    thread::spawn(move || {
        let health = gpu.health.clone();
        let on_device = move || {
            started.send(()).unwrap();
            // Longer than a failed step looks for a loss that explains it (200 ms).
            thread::sleep(Duration::from_millis(600));
            raise(&health);
        };
        gpu.client.exclusive(on_device).is_ok()
    });
    begun.recv_timeout(LONG).expect("the device thread took it");
}

#[test]
fn regression_a_step_whose_readback_never_began_still_reads_its_late_errors() {
    // regression: a timed segment that failed ended the step before the readback, so nothing
    // waited for the step's other errors, and the next engine was told about them.
    let Some((one, other)) = two_engines() else { return };
    let full = |health: &DeviceHealth| health.record(out_of_memory());
    let failed = block_on(one.read_step("forward", || -> Result<DeviceTensor, ResidentError> {
        let out = one.upload_f32(&[1.0]);
        raise_late(&one, full);
        one.gate.keep_error(Some("a timed segment".into()));
        Ok(out)
    }));
    assert!(matches!(failed, Err(ResidentError::OutOfMemory(_))), "{failed:?}");
    block_on(other.drain()).expect("no error is left behind");

    // Nor when the step itself fails with a failed segment behind it.
    let refused = block_on(one.read_step("forward", || -> Result<DeviceTensor, ResidentError> {
        raise_late(&one, full);
        one.gate.keep_error(Some("a timed segment".into()));
        Err(ResidentError::Readback("refused".into()))
    }));
    assert!(matches!(refused, Err(ResidentError::Readback(why)) if why == "refused"));
    block_on(other.drain()).expect("no error is left behind");
}

#[test]
fn regression_the_late_error_of_a_step_that_never_ended_is_not_the_next_ones() {
    // regression: the turn passed on at once, and the next engine was told of the error.
    let Some((one, other)) = two_engines() else { return };
    let full = |health: &DeviceHealth| health.record(out_of_memory());
    for next in STEPS {
        let bug = || {
            raise_late(&one, full);
            panic!("a bug")
        };
        let panicked = catch_unwind(AssertUnwindSafe(|| block_on(one.checked::<()>("upload", bug))));
        assert!(panicked.is_err());
        next(&other, &|| ()).expect("after a panic");

        // A cancelled step drops its turn and nothing else.
        let given_up = block_on(one.turn()).expect("the device is free");
        raise_late(&one, full);
        drop(given_up);
        next(&other, &|| ()).expect("after a cancelled step");
        assert!(other.health.turns.0.lock().unread.is_empty(), "waited for once");
    }
}

#[test]
fn a_device_lost_by_a_step_that_never_ended_is_lost_to_the_next() {
    for next in STEPS {
        let Some((one, other)) = two_engines() else { return };
        let given_up = block_on(one.turn()).expect("the device is free");
        raise_late(&one, |health| health.mark_lost("Unknown: reset".into()));
        drop(given_up);
        let lost = next(&other, &|| ());
        assert!(matches!(&lost, Err(ResidentError::DeviceLost(why)) if why == "Unknown: reset"), "{lost:?}");
    }
}

#[test]
fn a_step_that_fails_or_panics_gives_the_device_to_the_next() {
    let Some((one, other)) = two_engines() else { return };
    let refused = block_on(one.read_step("forward", || {
        one.health.record(out_of_memory());
        Err(ResidentError::Readback("refused".into()))
    }));
    assert!(matches!(refused, Err(ResidentError::Readback(_))), "its own reason: {refused:?}");
    block_on(other.drain()).expect("no error is left behind");

    let panicked = catch_unwind(AssertUnwindSafe(|| block_on(one.checked("upload", || panic!("a bug")))));
    assert!(panicked.is_err());
    block_on(other.drain()).expect("the turn ended with the panic");
}
