//! What stays in memory, with experts of one value a projection and no reader: the tests put
//! them in themselves.

use super::*;
use crate::tutil::zeros_f32;

/// What an expert of these tests takes.
const BYTES: u64 = 3 * 4;

fn cache(experts: u64, half_life: u64) -> Cache {
    Cache::new(experts * BYTES, half_life)
}

/// Ask for `expert` of layer 0, read it if it is not in memory, and drop it. Whether it was read.
fn use_once(cache: &mut Cache, expert: u32) -> bool {
    let (_held, missing) = cache.admit(0, &[expert], BYTES).expect("nothing is in use");
    missing.iter().for_each(|key| place(cache, *key));
    !missing.is_empty()
}

fn place(cache: &mut Cache, key: Key) {
    for part in 0..3 {
        assert_eq!(cache.put(key, part, Ok(zeros_f32(vec![1]))), part == 2);
    }
}

/// The experts of layer 0 in memory, in order.
fn in_memory(cache: &Cache) -> Vec<u32> {
    let mut experts: Vec<u32> = cache.entries.keys().map(|key| key.1).collect();
    experts.sort_unstable();
    experts
}

fn ready(held: &Held) -> &Arc<Expert> {
    match held {
        Held::Ready(expert) => expert,
        Held::Arriving(arriving) => arriving.get().expect("placed").as_ref().expect("no part failed"),
    }
}

#[test]
fn of_experts_used_as_often_the_one_used_longest_ago_goes_first() {
    let mut cache = cache(3, 100);
    for expert in [0, 1, 2] {
        assert!(use_once(&mut cache, expert));
    }
    for (expert, left) in [(3, [1, 2, 3]), (4, [2, 3, 4])] {
        assert!(use_once(&mut cache, expert));
        assert_eq!(in_memory(&cache), left);
        assert_eq!(cache.used(), 3 * BYTES);
    }
    assert!(!use_once(&mut cache, 2), "still in memory");
    // 2 has two uses now, so 3 goes although 2 came before it.
    assert!(use_once(&mut cache, 5));
    assert_eq!(in_memory(&cache), [2, 4, 5]);
}

#[test]
fn an_expert_used_often_stays_until_its_uses_are_long_ago() {
    let mut cache = cache(2, 4);
    for _ in 0..4 {
        use_once(&mut cache, 0);
    }
    // Each of these is used once. The 4 uses count as 2 after 4 calls, and as 1 after 8: then the
    // two are used as often, and 0 longer ago.
    for expert in 1..=8 {
        assert!(use_once(&mut cache, expert));
        assert_eq!(in_memory(&cache), [0, expert]);
    }
    assert!(use_once(&mut cache, 9));
    assert_eq!(in_memory(&cache), [8, 9]);
}

#[test]
fn an_expert_in_use_or_on_its_way_never_makes_room() {
    let mut cache = cache(2, 100);
    let (held, missing) = cache.admit(0, &[0], BYTES).unwrap();
    assert!(cache.admit(0, &[1, 2], BYTES).is_none(), "0 is being read");
    place(&mut cache, missing[0]);
    assert!(cache.admit(0, &[1, 2], BYTES).is_none(), "0 is held");
    assert_eq!((in_memory(&cache), cache.used()), (vec![0], BYTES), "a refusal changes nothing");

    // One more fits beside it. It goes, and not the older one that is held.
    use_once(&mut cache, 1);
    use_once(&mut cache, 2);
    assert_eq!(in_memory(&cache), [0, 2]);

    // Those asked for are not dropped for the others asked for with them.
    let first = Arc::as_ptr(ready(&held[0]));
    drop(held);
    let (held, missing) = cache.admit(0, &[3, 0], BYTES).unwrap();
    assert_eq!((missing, in_memory(&cache)), (vec![(0, 3)], vec![0, 3]));
    assert!(std::ptr::eq(first, Arc::as_ptr(ready(&held[1]))));
}

#[test]
fn a_smaller_budget_drops_what_is_over_it_at_the_next_call() {
    let mut cache = cache(3, 100);
    for expert in [0, 1, 2] {
        use_once(&mut cache, expert);
    }
    cache.set_budget(BYTES);
    assert_eq!(in_memory(&cache), [0, 1, 2]);
    assert!(!use_once(&mut cache, 0), "the one asked for is not dropped");
    assert_eq!((in_memory(&cache), cache.used()), (vec![0], BYTES));
}

#[test]
fn what_is_dropped_for_the_system_is_idle_and_goes_in_the_same_order() {
    let mut cache = cache(4, 100);
    let (held, missing) = cache.admit(0, &[0], BYTES).unwrap();
    place(&mut cache, missing[0]);
    for expert in [1, 2, 3, 1] {
        use_once(&mut cache, expert);
    }
    assert_eq!(cache.drop_idle(BYTES + 1), 2 * BYTES, "as many whole ones as that takes");
    assert_eq!((in_memory(&cache), cache.used()), (vec![0, 1], 2 * BYTES), "0 is held, and 1 was used twice");
    assert_eq!(cache.drop_idle(u64::MAX), BYTES);
    assert_eq!((in_memory(&cache), cache.drop_idle(1)), (vec![0], 0), "none is left that nobody uses");
    drop(held);
    assert_eq!((cache.drop_idle(0), cache.drop_idle(1)), (0, BYTES));
}

#[test]
fn the_weights_of_an_expert_that_goes_are_handed_out_once() {
    let mut cache = cache(2, 100);
    use_once(&mut cache, 0);
    let held = cache.admit(0, &[0], BYTES).unwrap().0;
    let expert = ready(&held[0]);
    let mut weights = [&expert.gate, &expert.up, &expert.down].map(|t| t.as_f32().unwrap().as_ptr());
    use_once(&mut cache, 1);
    assert!(cache.take_evicted().is_empty(), "both fit");
    drop(held);
    use_once(&mut cache, 1);

    let memory = |evicted: Vec<Tensor>| -> Vec<*const f32> { evicted.iter().map(|t| t.as_f32().unwrap().as_ptr()).collect() };
    let _in_use = cache.admit(0, &[2], BYTES).unwrap();
    let mut evicted = memory(cache.take_evicted());
    weights.sort_unstable();
    evicted.sort_unstable();
    assert_eq!(evicted, weights, "0 made room for 2");
    assert!(cache.take_evicted().is_empty());
    assert_eq!((cache.drop_idle(1), cache.take_evicted().len()), (BYTES, 3), "1, for the system");
}

#[test]
fn regression_nobody_gets_the_room_of_weights_that_are_not_free_yet() {
    // regression: a caller that dropped a large expert for a small one freed it without the lock,
    // and another could fill the difference before that.
    let mut cache = Cache::new(2 * BYTES, 100);
    drop(cache.admit(0, &[0], 2 * BYTES).unwrap());
    for part in 0..3 {
        cache.put((0, 0), part, Ok(zeros_f32(vec![2])));
    }
    // The first caller, for an expert of a layer whose experts are half as large.
    let _first = cache.admit(1, &[0], BYTES).unwrap();
    let (evicted, leaving) = (cache.take_evicted(), cache.take_leaving());
    assert_eq!((evicted.len(), leaving), (3, BYTES), "one takes the place of half of the other");
    assert_eq!((cache.used(), cache.taken()), (BYTES, 2 * BYTES), "as much as before");
    // The second, before the first has freed anything.
    assert!(cache.admit(1, &[1], BYTES).is_none(), "both would take more than the budget");
    drop(evicted);
    cache.freed(leaving);
    let _second = cache.admit(1, &[1], BYTES).expect("room, now that it is free");
    assert_eq!((cache.taken(), cache.take_leaving()), (2 * BYTES, 0), "nothing was dropped for it");
}

#[test]
fn an_expert_asked_for_twice_is_read_once() {
    let mut cache = cache(2, 100);
    let (first, missing) = cache.admit(0, &[7, 7], BYTES).unwrap();
    let (second, none) = cache.admit(0, &[7], BYTES).unwrap();
    assert_eq!((missing.as_slice(), none.len(), cache.used()), (&[(0, 7)][..], 0, BYTES));
    place(&mut cache, (0, 7));
    let all: Vec<_> = first.iter().chain(&second).map(ready).collect();
    assert!(all.iter().all(|expert| Arc::ptr_eq(expert, all[0])), "one expert for all of them");
}

#[test]
fn an_expert_counts_as_the_most_it_may_take_until_it_is_placed() {
    let mut cache = Cache::new(100, 100);
    let (_held, missing) = cache.admit(0, &[0], 90).unwrap();
    assert_eq!(cache.used(), 90);
    assert!(cache.admit(0, &[1], 90).is_none(), "two of them may not fit");
    place(&mut cache, missing[0]);
    assert_eq!(cache.used(), BYTES);
}

#[test]
fn an_expert_with_a_part_that_failed_is_forgotten_with_the_first_reason() {
    let mut cache = cache(1, 100);
    let (held, _) = cache.admit(0, &[0], BYTES).unwrap();
    assert!(!cache.put((0, 0), 1, Err(anyhow::anyhow!("inner").context("outer"))));
    assert!(!cache.put((0, 0), 0, Ok(zeros_f32(vec![1]))));
    assert!(cache.put((0, 0), 2, Err(anyhow::anyhow!("later"))));
    let Held::Arriving(arriving) = &held[0] else { panic!("it was never in memory") };
    assert_eq!(arriving.get().expect("an answer").as_ref().err().map(String::as_str), Some("outer: inner"));
    assert_eq!((in_memory(&cache), cache.used()), (Vec::new(), 0));
    assert!(use_once(&mut cache, 0), "asked for again, it is read again");
}
