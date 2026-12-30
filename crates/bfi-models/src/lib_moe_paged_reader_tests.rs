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

/// Room for every expert, and in an eighth of it for the buffers of several readers: a toy's
/// projection is smaller than the block of the file it is read with.
fn for_several_readers(sizes: &ExpertSizes) -> u64 {
    8 * sizes.total_bytes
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
    let (_dir, store) = store(refused, for_several_readers);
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
    let (_dir, store) = store(alone, for_several_readers);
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

#[test]
fn regression_a_caller_runs_the_first_expert_while_the_next_is_on_its_way() {
    // regression: it had none of them before it had them all, so it computed nothing meanwhile.
    let (ran, first_ran) = mpsc::channel();
    let (uploads, first_ran) = (AtomicUsize::new(0), std::sync::Mutex::new(first_ran));
    let after_the_first = move || {
        // The second expert's first projection: the one reader takes them in order.
        if uploads.fetch_add(1, SeqCst) == 3 {
            let told = first_ran.lock().unwrap().recv_timeout(Duration::from_secs(30));
            anyhow::ensure!(told.is_ok(), "the first expert was not run before the second came");
        }
        Ok(())
    };
    let (_dir, store) = store(after_the_first, |sizes| sizes.min_budget);
    let mut got = 0;
    let all = store.each(0, &[1, 4], &mut |_| {
        got += 1;
        // Nobody waits for the second's.
        let _ = ran.send(());
        Ok(())
    });
    all.unwrap();
    assert_eq!(got, 2);
}

#[test]
fn an_expert_that_came_while_another_ran_was_not_waited_for() {
    let (_dir, store) = store(|| Ok(()), |sizes| sizes.min_budget);
    let mut waited = Vec::new();
    let all = store.each(1, &[0, 3], &mut |_| {
        waited.push(store.stats().now().times.waited_ns);
        // Here once the second expert is, too: a wait of this request, and counted as such.
        drop(store.get(1, &[3])?);
        waited.push(store.stats().now().times.waited_ns);
        Ok(())
    });
    all.unwrap();
    assert_eq!(waited[1], waited[2], "it was there when the first had run");
}

#[test]
fn regression_the_wait_for_room_is_not_counted_as_one_for_an_expert() {
    // regression: it was when the first expert was on its way, and not when it was there.
    let (_dir, store) = store(|| Ok(()), |sizes| sizes.min_budget);
    let both = store.get(0, &[0, 1]).unwrap();
    let before = store.stats().now();
    std::thread::scope(|scope| {
        let asks = scope.spawn(|| store.get(0, &[2, 3]).map(drop));
        while store.refused() == 0 {
            assert!(!asks.is_finished(), "it did not wait");
            std::thread::yield_now();
        }
        std::thread::sleep(20 * UPLOAD);
        let room = std::time::Instant::now();
        drop(both);
        asks.join().unwrap().unwrap();
        let waited = store.stats().now().since(&before).times.waited_ns;
        assert!(u128::from(waited) <= room.elapsed().as_nanos(), "{waited} ns: longer than there was room");
    });
}

/// Every expert is served, two at once, and the budget is whole and kept to.
fn serves(store: &PagedExperts) {
    let n = N_EXPERT as u32;
    for (layer, expert) in [0, 1].into_iter().flat_map(|layer| (0..n).map(move |expert| (layer, expert))) {
        assert_eq!(store.get(layer, &[expert, (expert + 1) % n]).unwrap().len(), 2, "blk.{layer}, expert {expert}");
    }
    let used = store.stats().now();
    assert!(used.held_bytes <= used.peak_bytes && used.peak_bytes <= used.budget_bytes, "{used:?}");
    assert_eq!([0, 1].map(|layer| store.capacity(layer)), [N_USED; 2]);
}

#[test]
fn a_request_that_stops_halfway_leaves_a_store_that_serves_the_next() {
    let uploads = AtomicUsize::new(0);
    // The second expert's first projection: the one reader takes them in order.
    let the_fourth_fails = move || {
        anyhow::ensure!(uploads.fetch_add(1, SeqCst) != 3, "the fourth fails");
        Ok(())
    };
    let (_dir, store) = store(the_fourth_fails, |sizes| sizes.min_budget);
    let mut ran = 0;
    let failed = store.each(0, &[1, 4], &mut |_| {
        ran += 1;
        Ok(())
    });
    let failed = format!("{:#}", failed.unwrap_err());
    assert!(failed.contains("expert 4") && failed.contains("the fourth fails"), "{failed}");
    assert_eq!(ran, 1, "the first came, and the second did not");
    serves(&store);

    // Neither is in memory: the last ones served were 4 and 0.
    let stopped = store.each(1, &[1, 2], &mut |_| anyhow::bail!("stopped"));
    assert_eq!(stopped.unwrap_err().to_string(), "stopped");
    serves(&store);
}
