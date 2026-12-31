//! Paged experts whose memory other programs need, on a machine whose free memory a test says.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::*;

/// More than any toy holds: with nothing available, its experts may take nothing.
const KEEP_FREE: u64 = 1 << 40;
const PLENTY: u64 = u64::MAX;
/// Often enough that no test waits for a look.
const OFTEN: Duration = Duration::from_millis(1);
/// Longer than anything here takes on any machine. Only a test that fails waits for it.
const LONG: Duration = Duration::from_secs(60);

/// A budget of `bytes` on a machine with plenty available, and what says how much that is.
fn shared(bytes: u64, every: Duration) -> (Arc<AtomicU64>, ExpertBudget) {
    let available = Arc::new(AtomicU64::new(PLENTY));
    let seen = Arc::clone(&available);
    (available, ExpertBudget::new(bytes, Some(KEEP_FREE), move || Some(seen.load(SeqCst))).looking_every(every))
}

/// The counters once they are as `is` says.
fn once(what: &str, stats: &ExpertStats, is: impl Fn(&ExpertUse) -> bool) -> ExpertUse {
    let start = Instant::now();
    loop {
        let now = stats.now();
        if is(&now) {
            return now;
        }
        assert!(start.elapsed() < LONG, "{what}: {now:?}");
        std::thread::yield_now();
    }
}

fn read_all(store: &PagedExperts) {
    let all: Vec<u32> = (0..N_EXPERT as u32).collect();
    [0, 1].into_iter().for_each(|layer| drop(store.get(layer, &all).unwrap()));
}

#[test]
fn regression_idle_experts_go_while_other_programs_need_the_memory() {
    // regression: a budget planned at the load was kept whatever other programs took later, and a
    // machine with 0.5 GB left read and wrote its page file.
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let sizes = sizes(&file);
    let budget = 2 * sizes.total_bytes;
    let (available, shared) = shared(budget, OFTEN);
    let store = paged_on(Arc::new(CpuBackend), &toy, &file, shared);
    let stats = store.stats();
    read_all(&store);
    let full = stats.now();
    assert!(full.budget_bytes == budget && full.held_bytes >= sizes.total_bytes, "{full:?}");

    available.store(0, SeqCst);
    let least = budget - stats.spare_bytes();
    let cut = once("given back", &stats, |now| now.budget_bytes == least && now.held_bytes <= least);
    assert_eq!(cut.asked, full.asked, "without being asked for an expert");
    assert!(cut.budget_bytes >= sizes.min_budget, "{cut:?}");
    assert_eq!([0, 1].map(|layer| store.capacity(layer)), [N_USED; 2], "one token's experts of a layer always run");
    assert_eq!(store.get(1, &[2, 4]).unwrap().len(), 2);

    available.store(PLENTY, SeqCst);
    once("had again", &stats, |now| now.budget_bytes == budget);
    read_all(&store);
    assert!(stats.now().held_bytes >= sizes.total_bytes);
}

#[test]
fn regression_a_budget_the_system_refused_comes_back_when_there_is_room() {
    // regression: what was refused once stayed off the budget for as long as the model was loaded.
    let toy = MoeToy::qwen3moe().with_packed_experts();
    let (_dir, file) = open(&toy);
    // An eighth of it holds the buffers of several readers.
    let bytes = 8 * sizes(&file).total_bytes;
    let [full, room] = [(); 2].map(|()| Arc::new(AtomicBool::new(false)));
    let (is_full, has_room) = (Arc::clone(&full), Arc::clone(&room));
    let backend = Recording::uploading_after(move || {
        anyhow::ensure!(!is_full.load(SeqCst), bfi_core::NoMemory { bytes: 1 });
        Ok(())
    });
    // The machine does not say what is available before it has room.
    let available = move || has_room.load(SeqCst).then_some(PLENTY);
    let budget = ExpertBudget::new(bytes, Some(KEEP_FREE), available).looking_every(OFTEN);
    let store = paged_on(Arc::new(backend), &toy, &file, budget);
    let stats = store.stats();
    drop(store.get(0, &[0, 1, 2, 3, 4]).unwrap());

    full.store(true, SeqCst);
    assert!(store.get(1, &[0]).is_err(), "no expert that went made room");
    full.store(false, SeqCst);
    assert_eq!(stats.now().budget_bytes, bytes - stats.spare_bytes(), "all that could go went");
    room.store(true, SeqCst);
    once("had again", &stats, |now| now.budget_bytes == bytes);
    read_all(&store);
}

#[test]
fn experts_in_use_stay_whatever_others_need() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let budget = 2 * sizes(&file).total_bytes;
    let (available, shared) = shared(budget, OFTEN);
    let store = paged_on(Arc::new(CpuBackend), &toy, &file, shared);
    let stats = store.stats();
    let kept = store.get(0, &[0, 1]).unwrap();
    // Used later and more often, and idle.
    read_all(&store);
    read_all(&store);

    available.store(0, SeqCst);
    let least = budget - stats.spare_bytes();
    let cut = once("given back", &stats, |now| now.held_bytes <= least);
    let again = store.get(0, &[0, 1]).unwrap();
    assert!(kept.iter().zip(&again).all(|(kept, again)| Arc::ptr_eq(kept, again)));
    assert_eq!(stats.now().bytes_read, cut.bytes_read, "they were in memory");
}

#[test]
fn no_expert_goes_for_memory_that_only_had_to_be_returned() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let bytes = 2 * sizes(&file).total_bytes;
    let asked = Arc::new(AtomicU64::new(0));
    let seen = Arc::clone(&asked);
    // Every look finds nothing, and plenty once the allocator has returned what it kept.
    let available = move || Some(if seen.fetch_add(1, SeqCst) % 2 == 0 { 0 } else { PLENTY });
    let budget = ExpertBudget::new(bytes, Some(KEEP_FREE), available).looking_every(OFTEN);
    let store = paged_on(Arc::new(CpuBackend), &toy, &file, budget);
    let stats = store.stats();
    read_all(&store);
    let full = stats.now();
    let since = asked.load(SeqCst);
    let later = once("looked at", &stats, |_| asked.load(SeqCst) >= since + 20);
    assert_eq!((later.budget_bytes, later.held_bytes), (bytes, full.held_bytes));
}

#[test]
fn a_budget_that_moves_while_a_model_answers_changes_no_bit() {
    for toy in toys() {
        let name = toy.family.name;
        let want = bits(&logits(toy.load().unwrap().as_ref(), TOKENS.len()));
        let (_dir, file) = open(&toy);
        let bytes = 2 * sizes(&file).total_bytes;
        let looks = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&looks);
        // Nothing left, and plenty again, by turns. A look that finds nothing asks twice.
        let available = move || Some(if seen.fetch_add(1, SeqCst) % 3 == 2 { PLENTY } else { 0 });
        let budget = ExpertBudget::new(bytes, Some(KEEP_FREE), available).looking_every(OFTEN);
        let (model, experts) = load_model_paged(&file, Arc::new(CpuBackend), budget).unwrap();
        let (start, before) = (Instant::now(), looks.load(SeqCst));
        loop {
            for chunk in [TOKENS.len(), 1] {
                assert_eq!(bits(&logits(model.as_ref(), chunk)), want, "{name}, {chunk} tokens at once");
            }
            // Asked at the end, so that the model has answered however slow the machine is.
            if looks.load(SeqCst) >= before + 20 {
                break;
            }
            assert!(start.elapsed() < LONG, "{name}: nobody looks");
        }
        let used = experts.now();
        assert!(used.peak_bytes <= bytes, "{name}: {used:?}");
    }
}

#[test]
fn only_a_budget_that_can_be_cut_is_watched() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let (least, bytes) = (sizes(&file).min_budget, 2 * sizes(&file).total_bytes);
    let watched = |budget: ExpertBudget| paged_on(Arc::new(CpuBackend), &toy, &file, budget).is_watched();
    assert!(watched(shared(bytes, LONG).1));
    assert!(!watched(bytes.into()), "a stated size");
    assert!(!watched(ExpertBudget::new(bytes, None, || Some(0))), "nothing to keep free");
    assert!(!watched(shared(least, LONG).1), "nothing to give up");
}

#[test]
fn dropping_the_experts_ends_the_thread_that_looks_at_once() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let (available, shared) = shared(2 * sizes(&file).total_bytes, 60 * LONG);
    let store = paged_on(Arc::new(CpuBackend), &toy, &file, shared);
    assert!(store.is_watched() && Arc::strong_count(&available) == 2, "the thread asks it");
    let (done, dropped) = mpsc::channel();
    std::thread::spawn(move || {
        drop(store);
        // Nobody listens any more once the test has failed.
        let _ = done.send(());
    });
    dropped.recv_timeout(LONG).expect("it waits for the next look");
    assert_eq!(Arc::strong_count(&available), 1, "the thread is gone");
}
