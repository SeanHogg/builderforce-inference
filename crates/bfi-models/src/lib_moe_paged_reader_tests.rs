//! The readers of paged experts on a backend that takes its time to place one, or has no memory
//! for it.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc;
use std::time::Duration;

use bfi_core::NoMemory;

use super::*;

/// How long an upload takes here: long enough for the readers to be at one together.
const UPLOAD: Duration = Duration::from_millis(5);

/// What a packed toy's experts get when each upload runs `before` first, through `budget` of
/// their sizes. The file stays for as long as its directory does.
fn store(before: impl Fn() -> anyhow::Result<()> + Send + Sync + 'static, budget: impl FnOnce(&ExpertSizes) -> u64) -> (tempfile::TempDir, PagedExperts) {
    let toy = MoeToy::qwen3moe().with_packed_experts();
    let (dir, file) = open(&toy);
    let store = paged_on(Arc::new(Recording::uploading_after(before)), &toy, &file, budget(&sizes(&file)));
    (dir, store)
}

/// The answers to three callers that together want every expert, or a panic when they do not all
/// have one after a minute.
fn answers(store: PagedExperts) -> Vec<Result<usize, String>> {
    assert!(store.stats().now().times.readers >= 3);
    let (done, got) = mpsc::channel();
    std::thread::spawn(move || {
        let ask = |layer: usize, experts: &[u32]| store.get(layer, experts).map(|got| got.len()).map_err(|e| format!("{e:#}"));
        let answers: Vec<_> = std::thread::scope(|scope| {
            let wanted: [(usize, &[u32]); 3] = [(0, &[0, 1, 2, 3, 4]), (1, &[0, 1, 2, 3, 4]), (0, &[1, 3])];
            let callers = wanted.map(|(layer, experts)| scope.spawn(move || ask(layer, experts)));
            callers.into_iter().map(|caller| caller.join().unwrap()).collect()
        });
        // Its readers have the file open, whose directory goes next.
        drop(store);
        // Nobody listens any more after the minute.
        let _ = done.send(answers);
    });
    got.recv_timeout(Duration::from_secs(60)).expect("the readers try again and again")
}

#[test]
fn regression_readers_that_are_all_refused_give_up() {
    // regression: a reader that stepped aside woke the ones that had before it, and three of them
    // did so in turn for ever.
    let refused = || {
        std::thread::sleep(UPLOAD);
        Err(NoMemory { bytes: 1 }.into())
    };
    let (_dir, store) = store(refused, |sizes| 2 * sizes.total_bytes);
    for answer in answers(store) {
        assert!(answer.as_ref().is_err_and(|why| why.contains("1 bytes could not be allocated")), "{answer:?}");
    }
}

#[test]
fn readers_that_are_refused_together_are_served_one_by_one() {
    let placing = AtomicUsize::new(0);
    let alone = move || {
        placing.fetch_add(1, SeqCst);
        std::thread::sleep(UPLOAD);
        // With itself, those that are at an upload now.
        match placing.fetch_sub(1, SeqCst) {
            1 => Ok(()),
            _ => Err(NoMemory { bytes: 1 }.into()),
        }
    };
    let (_dir, store) = store(alone, |sizes| 2 * sizes.total_bytes);
    assert_eq!(answers(store), [Ok(N_EXPERT), Ok(N_EXPERT), Ok(2)]);
}

#[test]
fn the_time_of_an_expert_is_counted_where_it_went() {
    let slow = || {
        std::thread::sleep(UPLOAD);
        Ok(())
    };
    // The least budget has one reader.
    let (_dir, store) = store(slow, |sizes| sizes.min_budget);
    let before = store.stats().now();
    assert_eq!((before.times.readers, before.times.jobs, before.times.waited_ns), (1, 0, 0));
    drop(store.get(0, &[0]).unwrap());
    let read = store.stats().now();
    let (times, upload) = (read.times, UPLOAD.as_nanos() as u64);
    assert_eq!(times.jobs, 3, "its three projections");
    assert!(times.placed_ns >= 3 * upload && times.read_ns > 0, "{times:?}");
    assert!(times.waited_ns >= times.read_ns + times.placed_ns, "one reader did all of it meanwhile: {times:?}");
    assert!(times.queued_ns >= (1 + 2) * upload, "the second waited for the first, and the third for both: {times:?}");

    drop(store.get(0, &[0]).unwrap());
    assert_eq!(store.stats().now().since(&read).times, ExpertTimes { readers: 1, ..ExpertTimes::default() }, "it was in memory");
}
