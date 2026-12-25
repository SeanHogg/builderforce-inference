//! A real device loss: wgpu's `Device::destroy` while another thread waits for the GPU.
//! One test, in a process of its own, because the process has one device and it dies here.

use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

use bfi_core::resident::{block_on, open_native, probe_native, Gpu, ResidentError};

/// Longer than any of this takes on a software GPU, far shorter than the wait's own limit.
const LONG: Duration = Duration::from_secs(120);

fn is_lost<T>(ended: Result<T, ResidentError>) -> bool {
    matches!(ended, Err(ResidentError::DeviceLost(_)))
}

/// Work and readbacks until one fails.
fn read_until_it_fails(gpu: Gpu, started: impl Fn()) -> ResidentError {
    let a = gpu.upload_f32(&vec![0.0; 1 << 18]);
    let one = gpu.upload_f32(&vec![1.0; 1 << 18]);
    loop {
        for _ in 0..40 {
            gpu.add_inplace(&a, &one);
        }
        match block_on(gpu.read_f32(&a)) {
            Ok(_) => started(),
            Err(e) => return e,
        }
    }
}

#[test]
fn regression_a_destroyed_device_ends_the_wait_and_refuses_everything_after() {
    let Some(gpu) = bfi_core::gpu_or_skip(open_native(), "the lost device test") else { return };
    let kept = gpu.upload_f32(&[1.0, 2.0]);
    assert_eq!(block_on(gpu.read_f32(&kept)).unwrap(), [1.0, 2.0]);

    let (started, waiting) = channel();
    let (ended, end) = channel();
    let theirs = gpu.clone();
    thread::spawn(move || {
        let error = read_until_it_fails(theirs, move || {
            let _ = started.send(());
        });
        let _ = ended.send(error);
    });
    waiting.recv_timeout(LONG).expect("the first readback");
    gpu.destroy_device();
    let error = end.recv_timeout(LONG).expect("the wait never ended");
    assert!(matches!(error, ResidentError::DeviceLost(_)), "{error}");

    let (done, after) = channel();
    thread::spawn(move || {
        assert!(gpu.lost().is_some());
        for _ in 0..2 {
            assert!(is_lost(block_on(gpu.read_f32(&kept))));
            assert!(is_lost(block_on(gpu.drain())));
            assert!(is_lost(block_on(gpu.checked("upload", || gpu.upload_f32(&[1.0])))));
        }
        // What an engine does with a dead model.
        drop(kept);
        gpu.release_unused();
        assert!(open_native().is_none(), "a lost device stays lost in this process");
        let why = probe_native().unwrap_err();
        assert!(why.starts_with("the GPU device was lost ("), "{why}");
        assert!(why.ends_with("); restart the app to use the GPU again"), "{why}");
        done.send(()).unwrap();
    });
    after.recv_timeout(LONG).expect("a call after the loss hung or panicked");
}
