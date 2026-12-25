//! What a support probe says while the device opens, and after opening it failed. The
//! drivers here are closures; `tests/device_lost.rs` loses a real device.

use std::sync::mpsc::channel;
use std::time::Duration;

use super::*;

const LONG: Duration = Duration::from_secs(60);

fn leaked<T: Clone + Send + 'static>(what: &'static str, limit: Duration) -> &'static Opening<T> {
    Box::leak(Box::new(Opening::new(what, limit)))
}

/// The probe over an opened device that reads `Ok(1)`, else an adapter that reads `Ok(2)`.
fn probe(device: &'static Opening<()>, adapter: &'static Opening<u32>) -> Result<u32, String> {
    probed_from(device, |()| Ok(1), adapter, || Ok(2))
}

#[test]
fn the_adapter_answers_until_a_device_is_open() {
    let (device, adapter) = (leaked("open", LONG), leaked("probe", LONG));
    assert_eq!(probe(device, adapter), Ok(2));
    device.result(|| Ok(())).unwrap();
    assert_eq!(probe(device, adapter), Ok(1));
}

#[test]
fn regression_a_device_whose_opening_panicked_is_unsupported_for_good() {
    let (device, adapter) = (leaked("opening the GPU device", LONG), leaked("probe", LONG));
    assert_eq!(probe(device, adapter), Ok(2));
    device.result(|| panic!("no server")).unwrap_err();
    for _ in 0..2 {
        // The driver would work by now, and is not asked again.
        device.result(|| Ok(())).unwrap_err();
        assert_eq!(probe(device, adapter), Err("opening the GPU device panicked: no server".into()));
    }
}

#[test]
fn regression_a_probe_never_waits_for_a_hanging_open_and_a_late_finish_stays_unsupported() {
    let device = leaked("opening the GPU device", Duration::from_millis(300));
    let (probed, unprobed) = (leaked("probe", LONG), leaked("probe", LONG));
    probed.result(|| Ok(2)).unwrap();
    let (release, hang) = channel::<()>();
    let (finished, done) = channel();
    let opener = std::thread::spawn(move || {
        device.result(move || {
            let _ = hang.recv();
            let _ = finished.send(());
            Ok(())
        })
    });
    while matches!(device.seen(), Stage::Idle) {
        std::thread::yield_now();
    }
    // Answers at once, whether or not the adapter was probed: neither waits for `hang`,
    // which is not released before both were asked.
    let while_opening = (probe(device, probed), probe(device, unprobed));
    let failed = opener.join().unwrap().unwrap_err();
    assert_eq!(failed, "opening the GPU device did not finish within its limit of 0 s; restart the app to use the GPU again");
    // On a stalled machine the limit may already have passed when they were asked.
    if while_opening.0.is_ok() {
        assert_eq!(while_opening.0, Ok(2));
    }
    assert!(while_opening.1.is_err());
    assert_eq!(probe(device, probed), Err(failed.clone()));

    release.send(()).unwrap();
    done.recv().unwrap();
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(probe(device, probed), Err(failed), "a late finish turned the GPU back on");
}

#[test]
fn regression_two_probes_of_a_hanging_adapter_both_end_at_its_limit() {
    let (device, adapter) = (leaked::<()>("open", LONG), leaked::<u32>("the GPU adapter request", Duration::from_millis(50)));
    let hang = || -> Result<u32, String> {
        std::thread::sleep(Duration::from_secs(5));
        Ok(2)
    };
    let probes = [(); 2].map(|()| std::thread::spawn(move || probed_from(device, |()| Ok(1), adapter, hang)));
    for p in probes {
        assert_eq!(p.join().unwrap(), Err("the GPU adapter request did not finish within its limit of 0 s; restart the app to use the GPU again".into()));
    }
}
