use super::*;
use crate::device_choice::decision::Rates;
use crate::device_choice::fakes::{cache_in, key};

fn rates(cpu: f64, gpu: f64) -> ProbeRates {
    let both = |rate| Rates { prefill: rate, decode: rate / 3.0 };
    ProbeRates { cpu: both(cpu), gpu: both(gpu) }
}

/// The reason of the failure that holds for `model`.
fn failure(cache: &DeviceCache, model: &str) -> Option<String> {
    cache.get(&key(model))?.failure().map(|failed| failed.reason.clone())
}

#[test]
fn entries_survive_a_round_trip_and_hold_no_choice() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    assert_eq!(cache.get(&key("a")), None);
    cache.record(&key("a"), rates(100.0, 140.1), Some(0.125)).unwrap();
    cache.mark_failed(&key("b"), "out of memory").unwrap();

    let read = cache_in(&dir);
    let entry = read.get(&key("a")).unwrap();
    let measured = entry.measured.as_ref().unwrap();
    assert_eq!((measured.rates, measured.cpu_load), (rates(100.0, 140.1), Some(0.125)));
    assert!(measured.at > 0 && entry.failed.is_none());
    assert_eq!(failure(&read, "b").as_deref(), Some("out of memory"));

    let json: serde_json::Value = serde_json::from_slice(&fs::read(cache.path()).unwrap()).unwrap();
    let measured = &json[key("a").as_str()]["measured"];
    let mut fields: Vec<_> = measured.as_object().unwrap().keys().cloned().collect();
    fields.sort();
    assert_eq!(fields, ["at", "cpuLoad", "rates"]);
}

#[test]
fn regression_a_failure_keeps_the_measured_speeds() {
    // regression: it replaced them, so the GPU was measured again after it passed.
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    cache.record(&key("a"), rates(1.0, 2.0), None).unwrap();
    cache.mark_failed(&key("a"), "out of memory").unwrap();
    assert_eq!(failure(&cache, "a").as_deref(), Some("out of memory"));
    assert_eq!(cache.get(&key("a")).unwrap().measured.unwrap().rates, rates(1.0, 2.0));
    cache.record(&key("a"), rates(1.0, 3.0), None).unwrap();
    assert_eq!(failure(&cache, "a"), None, "the GPU worked again");
}

#[test]
fn a_failure_that_can_pass_does_not_replace_a_lasting_one() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    cache.lock().unwrap().insert_failed(&key("a"), "it crashed", true).unwrap();
    cache.mark_failed(&key("a"), "out of memory").unwrap();
    assert_eq!(failure(&cache, "a").as_deref(), Some("it crashed"));
    cache.record(&key("a"), rates(1.0, 2.0), None).unwrap();
    assert_eq!(failure(&cache, "a").as_deref(), Some("it crashed"));
}

#[test]
fn a_forgotten_entry_is_gone_and_the_others_stay() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    cache.forget(&key("a")).unwrap();
    cache.mark_failed(&key("a"), "device lost").unwrap();
    cache.mark_failed(&key("b"), "device lost").unwrap();
    cache.forget(&key("a")).unwrap();
    assert_eq!(cache.get(&key("a")), None);
    assert!(cache.get(&key("b")).is_some());
}

#[test]
fn a_key_to_measure_again_is_forgotten_once_per_process() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    cache.mark_failed(&key("a"), "device lost").unwrap();
    cache.forget_once(&key("a")).unwrap();
    assert_eq!(cache.get(&key("a")), None);
    cache.mark_failed(&key("a"), "lost again").unwrap();
    cache.forget_once(&key("a")).unwrap();
    assert!(cache.get(&key("a")).is_some(), "what the new measurement found stays");
    cache_in(&dir).forget_once(&key("a")).unwrap();
    assert_eq!(cache.get(&key("a")), None, "another process forgets for itself");
}

#[test]
fn a_malformed_or_oversized_file_counts_as_empty_and_the_next_entry_replaces_it() {
    let huge = " ".repeat(MAX_FILE_BYTES as usize + 1);
    for content in ["", "{\"a\": ", "[]", "{\"a\": {\"status\": \"unheard of\"}}", huge.as_str()] {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(&dir);
        fs::write(cache.path(), content).unwrap();
        assert!(cache.read().is_err_and(|e| e.kind() == ErrorKind::InvalidData));
        assert_eq!(cache.get(&key("a")), None);
        cache.record(&key("a"), rates(1.0, 2.0), None).unwrap();
        assert!(cache_in(&dir).get(&key("a")).is_some());
    }
}

#[test]
fn a_file_that_cannot_be_read_is_empty_and_not_written_over() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    fs::create_dir(cache.path()).unwrap();
    assert_eq!(cache.get(&key("a")), None);
    assert!(cache.mark_failed(&key("a"), "device lost").is_err());
    assert!(cache.path().is_dir());
}

#[test]
fn writers_at_once_lose_nothing() {
    let dir = tempfile::tempdir().unwrap();
    std::thread::scope(|s| {
        for writer in 0..8 {
            // Its own cache, as another process has.
            let mut cache = cache_in(&dir);
            // The lock is polled, so on a slow disk one writer can be passed over for long.
            cache.waits.change = Duration::from_secs(60);
            s.spawn(move || {
                for i in 0..5 {
                    cache.record(&key(&format!("{writer}/{i}")), rates(1.0, 2.0), None).unwrap();
                }
            });
        }
    });
    assert_eq!(cache_in(&dir).read().unwrap().len(), 40);
}

#[test]
fn a_temporary_file_of_a_dead_writer_stops_nobody() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    fs::write(cache.beside("tmp"), "half").unwrap();
    cache.mark_failed(&key("a"), "device lost").unwrap();
    assert!(cache.get(&key("a")).is_some() && !cache.beside("tmp").exists());
}

#[test]
fn the_oldest_entries_go_and_a_long_reason_is_cut() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let locked = cache.lock().unwrap();
    // The worst case in bytes: every character is written as an escape of six.
    let reason = "\u{1}".repeat(MAX_REASON_CHARS);
    let insert = |model: &str, at: u64| {
        let full = |entry: &mut Entry| {
            entry.measured = Some(Measured { rates: rates(1.0, 2.0), cpu_load: Some(0.1), at: 0 });
            entry.failed = Some(Failed { reason: reason.clone(), lasting: true, at });
        };
        locked.update(&key(model), full).unwrap();
    };
    for i in 0..MAX_ENTRIES as u64 {
        insert(&i.to_string(), 100 + i);
    }
    // Older than all the others, and new.
    insert("new", 1);
    drop(locked);
    assert_eq!(cache.read().unwrap().len(), MAX_ENTRIES);
    assert!(cache.get(&key("new")).is_some() && cache.get(&key("1")).is_some());
    assert_eq!(cache.get(&key("0")), None);

    cache.forget(&key("new")).unwrap();
    cache.mark_failed(&key("new"), &reason.repeat(2)).unwrap();
    assert_eq!(failure(&cache, "new"), Some(reason));
}
