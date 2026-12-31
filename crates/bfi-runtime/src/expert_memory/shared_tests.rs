//! A budget that `auto` chose, while the model it was chosen for is loaded.

use std::time::{Duration, Instant};

use super::*;

/// Wait until the experts of `engine` have a budget of `bytes`. The model's own thread looks once a
/// second, and only a test that fails waits for all of this time.
fn wait_for_budget(engine: &Engine, bytes: u64, what: &str) {
    let Some(Experts::Paged { stats, .. }) = engine.experts() else { panic!("{:?}", engine.experts()) };
    let start = Instant::now();
    while stats.now().budget_bytes != bytes {
        assert!(start.elapsed() < Duration::from_secs(60), "{what}: {:?}, and not {bytes}", stats.now());
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_loaded_model_leaves_others_the_reserve_it_was_loaded_with() {
    let toy = Toy::new();
    // One byte short of all of it. Half of what is available is less than 2 GiB: that is the reserve.
    let room = toy.takes.whole() - 1;
    let limits = with_left(2 * room);
    let choice = within(limits, || choose(&header(), &EngineOptions::default())).unwrap().expect("a model with experts");
    assert_eq!((choice.keep_free, limits.reserve()), (Some(room), Some(room)));

    let engine = toy.load(limits).unwrap();
    let (least, planned) = (toy.sizes.min_budget, toy.sizes.memory_bytes - 1);
    wait_for_budget(&engine, planned, "as it was loaded");
    let part = (least + planned) / 2;
    assert!(least < part && part < planned);
    let available = AVAILABLE.with(Arc::clone);
    // No expert is in memory yet, so what they may take is what is available less the reserve.
    available.store(room + part, SeqCst);
    wait_for_budget(&engine, part, "others need some of it");
    available.store(0, SeqCst);
    wait_for_budget(&engine, least, "others need all of it");
    available.store(u64::MAX, SeqCst);
    wait_for_budget(&engine, planned, "and leave");
}
