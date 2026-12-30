use std::path::Path;
use std::process::Command;

use super::*;
use crate::device_choice::fakes::{cache_in, key};

fn start(cache: &DeviceCache, model: &str) -> GpuWork {
    match cache.begin_gpu_work(&key(model)).unwrap() {
        Begin::Started(work) => work,
        other => panic!("{other:?}"),
    }
}

/// Leaves the marker of an attempt that did not end, as its process wrote it. The id is one
/// in use: only the lock says that the process is gone.
fn leave(cache: &DeviceCache, model: &str, earlier: u32) {
    fs::write(cache.marker_path(&key(model)), format!("{earlier} {}", std::process::id())).unwrap();
}

fn crashed(cache: &DeviceCache, model: &str) -> bool {
    let failed = cache.get(&key(model)).and_then(|entry| entry.failed);
    failed.is_some_and(|failed| failed.reason == CRASHED && failed.lasting)
}

const DIR: &str = "BFI_TEST_GPU_MARKER_DIR";
const STARTED: i32 = 7;

/// Runs [`the_process_that_ends_during_gpu_work`] on `dir`: a real one, whose marker the
/// system unlocks.
fn interrupt(dir: &tempfile::TempDir) {
    let (_, module) = module_path!().split_once("::").unwrap();
    let ended = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("{module}::the_process_that_ends_during_gpu_work")])
        .env(DIR, dir.path())
        .output()
        .unwrap();
    assert_eq!(ended.status.code(), Some(STARTED), "{ended:?}");
}

/// Does nothing unless [`interrupt`] started it.
#[test]
fn the_process_that_ends_during_gpu_work() {
    if let Some(dir) = std::env::var_os(DIR) {
        let _work = start(&DeviceCache::at(Path::new(&dir).join("device-choice.json")), "a");
        // Runs no destructor, as a driver fault or a kill does not.
        std::process::exit(STARTED);
    }
}

#[test]
fn regression_one_interruption_tries_the_gpu_again() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    interrupt(&dir);
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::Interrupted);
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::Interrupted, "looking does not count");
    drop(start(&cache, "a"));
    assert_eq!(cache.get(&key("a")), None);
}

#[test]
fn regression_two_interruptions_in_a_row_fail_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    interrupt(&dir);
    interrupt(&dir);
    assert!(matches!(cache.begin_gpu_work(&key("a")).unwrap(), Begin::Crashed));
    assert!(crashed(&cache, "a") && !cache.marker_path(&key("a")).exists());
    assert_eq!(cache.get(&key("b")), None);
}

#[test]
fn regression_work_that_ends_between_two_interruptions_resets_the_count() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    for _ in 0..3 {
        interrupt(&dir);
        drop(start(&cache, "a"));
    }
    interrupt(&dir);
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::Interrupted);
    assert_eq!(cache.get(&key("a")), None);
}

#[test]
fn regression_a_marker_that_cannot_be_written_is_not_left() {
    // regression: an attempt that never began left a file that could count.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.gpu");
    fs::write(&path, "1 1").unwrap();
    // Opened for reading alone, so the write fails.
    let error = GpuWork::start(path.clone(), File::open(&path).unwrap(), 1).unwrap_err();
    assert!(error.to_string().starts_with("write "), "{error:#}");
    assert!(!path.exists());
}

#[test]
fn regression_a_load_waits_for_another_process_that_has_the_marker() {
    // regression: it took the CPU at once, for as long as it ran.
    let dir = tempfile::tempdir().unwrap();
    let (cache, other) = (cache_in(&dir), cache_in(&dir));
    let work = start(&other, "a");
    std::thread::scope(|s| {
        let waiting = s.spawn(|| matches!(cache.begin_within(&key("a"), Duration::from_secs(60)), Ok(Begin::Started(_))));
        std::thread::sleep(2 * LOOK_EVERY);
        assert!(!waiting.is_finished());
        drop(work);
        assert!(waiting.join().unwrap());
    });
}

#[test]
fn a_damaged_marker_counts_as_one_interruption() {
    let numbers_only = std::process::id().to_string();
    for content in [&b"\0\0\0\0"[..], b"\xff\xfe", b"1", b"1 ", b" 1", b"many 12", numbers_only.as_bytes()] {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(&dir);
        let marker = cache.marker_path(&key("a"));
        fs::write(&marker, content).unwrap();
        let work = start(&cache, "a");
        // The new marker has the count, so a second one in a row still stops.
        assert_eq!(work.file.metadata().unwrap().len(), format!("1 {}", std::process::id()).len() as u64, "{content:?}");
        drop(work);
        leave(&cache, "a", 1);
        assert_eq!(cache.settle(&key("a")).unwrap(), Marker::Crashed);
    }
}

#[test]
fn a_process_id_in_use_again_does_not_hide_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    leave(&cache, "a", 1);
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::Crashed);
    assert!(crashed(&cache, "a"));
}

#[test]
fn a_marker_is_there_while_the_work_runs_and_gone_after_it() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let marker = cache.marker_path(&key("a"));
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::None);
    let work = start(&cache, "a");
    assert!(marker.exists());
    drop(work);
    assert!(!marker.exists());
    drop(start(&cache, "a"));
    assert_eq!(cache.get(&key("a")), None, "work that ended is not a crash");
}

#[test]
fn a_panic_during_the_work_clears_the_marker() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let worker = std::thread::scope(|s| {
        s.spawn(|| {
            let _work = start(&cache, "a");
            panic!("a bug in the engine");
        })
        .join()
    });
    assert!(worker.is_err());
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::None);
}

#[test]
fn a_live_process_keeps_its_key_busy_and_no_other() {
    let dir = tempfile::tempdir().unwrap();
    let (cache, other) = (cache_in(&dir), cache_in(&dir));
    let work = start(&cache, "a");
    assert!(matches!(other.begin_gpu_work(&key("a")).unwrap(), Begin::Busy));
    drop(start(&other, "b"));
    other.forget(&key("a")).unwrap();
    assert_eq!(other.settle(&key("a")).unwrap(), Marker::Live, "forgetting leaves a live marker");
    assert_eq!(other.get(&key("a")), None);
    drop(work);
    drop(start(&other, "a"));
}

#[test]
fn forgetting_a_key_forgets_its_interruptions() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    leave(&cache, "a", 1);
    cache.forget(&key("a")).unwrap();
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::None);
    assert_eq!(cache.get(&key("a")), None);
}

#[test]
fn an_empty_marker_is_not_an_interruption() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    fs::write(cache.marker_path(&key("a")), "").unwrap();
    assert_eq!(cache.settle(&key("a")).unwrap(), Marker::None);
    drop(start(&cache, "a"));
}

#[test]
fn a_process_that_opened_the_marker_before_the_work_ended_finds_it_empty() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let work = start(&cache, "a");
    let early = File::open(cache.marker_path(&key("a"))).unwrap();
    drop(work);
    assert_eq!(early.metadata().unwrap().len(), 0);
}
