//! What happens to the marker when the work under it fails: when the next bfi may take it,
//! and a driver that is still in a call this process gave up on.

use std::sync::{Arc, Mutex};

use super::*;

const LATE: &str = "the GPU did not open in time";

type Held = Arc<Mutex<Option<Box<dyn Send>>>>;

/// A cache whose driver is still at work after every failure, until what it holds is dropped.
fn stuck_cache(dir: &tempfile::TempDir) -> (DeviceCache, Held) {
    let held = Held::default();
    let driver = held.clone();
    let mut cache = cache_in(dir).kept_by(move |marker| {
        *driver.lock().unwrap() = Some(marker);
        true
    });
    // Nobody may wait for a marker of this process: it would take a minute.
    cache.waits.load = Duration::from_secs(60);
    cache.waits.adapter = Duration::from_secs(60);
    (cache, held)
}

fn too_late() -> Result<()> {
    bail!(LATE)
}

#[test]
fn regression_a_failure_is_recorded_before_the_marker_is_free() {
    // regression: a bfi that waited for the marker found no failure, and loaded the same model
    // on the full GPU.
    let clock = FakeClock::default();
    for probing in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let next = Arc::new(Mutex::new(None));
        let (waiting, answer) = (cache_in(&dir), next.clone());
        let cache = cache_in(&dir).kept_by(move |marker| {
            drop(marker);
            // The moment it is free, the next one has it.
            *answer.lock().unwrap() = Some(on_gpu(&waiting, &key("a"), is_full, || Ok(())));
            false
        });
        if probing {
            let mut bench = Bench::new(&cache, &clock, 50);
            bench.gpu_load_error = Some(FULL);
            run(&cache, &clock, &mut bench);
        } else {
            on_gpu(&cache, &key("a"), is_full, || -> Result<()> { bail!(FULL) }).unwrap_err();
        }
        let refused = next.lock().unwrap().take().expect("the marker was given up").expect_err("the GPU is full");
        assert_eq!(refused.reason, "GPU failed before: out of memory", "probing: {probing}");
    }
}

#[test]
fn regression_a_driver_given_up_on_keeps_its_marker_until_it_returns() {
    // regression: the marker went at the time limit, so a crash after it was never counted.
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let (cache, held) = stuck_cache(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    let refused = on_gpu(&cache, &key("a"), is_full, too_late).unwrap_err();
    assert_eq!(refused.reason, format!("the GPU failed: {LATE}"));
    assert!(bench.marker.exists());
    assert_eq!(cache_in(&dir).settle(&key("a")).unwrap(), Marker::Live, "another process sees it at work");

    // This process does not take the marker for another bfi's, and asks the driver nothing.
    for model in ["a", "b"] {
        assert_eq!(on_gpu(&cache, &key(model), is_full, || Ok(())).unwrap_err(), refused);
    }
    assert_eq!(run(&cache, &clock, &mut bench), refused);
    assert!(bench.asked.is_empty());
    assert_eq!(on_adapter(&cache, || Ok(())).unwrap_err().to_string(), refused.reason);

    drop(held.lock().unwrap().take());
    assert!(!bench.marker.exists(), "it returned, so nothing crashed");
    assert_eq!(cache.get(&key("a")), None);
    assert_eq!(run(&cache, &clock, &mut bench), refused, "a late driver is not asked again");
    on_gpu(&cache_in(&dir), &key("a"), is_full, || Ok(())).unwrap();
}

#[test]
fn regression_a_probe_and_an_adapter_request_given_up_on_keep_their_markers() {
    let clock = FakeClock::default();
    let dir = tempfile::tempdir().unwrap();
    let (cache, _held) = stuck_cache(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    bench.gpu_load_error = Some(LATE);
    assert_eq!(run(&cache, &clock, &mut bench).reason, format!("the GPU failed: {LATE}"));
    assert!(bench.marker.exists());

    let dir = tempfile::tempdir().unwrap();
    let (cache, _held) = stuck_cache(&dir);
    assert_eq!(on_adapter(&cache, too_late).unwrap_err().to_string(), LATE);
    assert!(cache.marker_path(&DeviceKey::adapter()).exists());
}

#[test]
fn regression_a_load_that_waits_for_a_driver_given_up_on_gets_the_reason() {
    let dir = tempfile::tempdir().unwrap();
    let (cache, _held) = stuck_cache(&dir);
    std::thread::scope(|s| {
        let mut waiting = None;
        let first = on_gpu(&cache, &key("a"), is_full, || {
            waiting = Some(s.spawn(|| on_gpu(&cache, &key("a"), is_full, || Ok(())).unwrap_err()));
            // It finds the marker taken, or comes after the limit: the answer is the same.
            std::thread::sleep(Duration::from_millis(100));
            too_late()
        });
        assert_eq!(waiting.unwrap().join().unwrap(), first.unwrap_err());
    });
}
