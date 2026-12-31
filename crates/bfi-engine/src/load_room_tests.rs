//! What shares the host's limit with a model that has experts: its prefix cache and its draft.

use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

use bfi_runtime::Limits;

use super::*;
use crate::experts::process::{with_left, AVAILABLE, LIMITS};

/// Why the draft of `loaded` was refused.
fn refused_draft(loaded: &Loaded) -> Kind {
    match &loaded.draft_status {
        Some(DraftStatus::Refused(e)) => e.kind,
        other => panic!("{other:?}"),
    }
}

fn assert_drafts(loaded: &Loaded) {
    assert!(matches!(loaded.draft_status, Some(DraftStatus::Ready { .. })), "{:?}", loaded.draft_status);
}

/// The size of its prefix cache is `bytes`.
fn assert_cache(loaded: &Loaded, bytes: u64, what: &str) {
    let bytes = usize::try_from(bytes).unwrap();
    // One of no bytes fits nothing.
    assert_eq!((loaded.prefix.fits(bytes), loaded.prefix.fits(bytes + 1)), (bytes > 0, false), "{what}: a cache of {bytes} bytes");
}

#[test]
fn a_draft_beside_paged_experts_has_its_memory_from_theirs() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let load = |size: u64, cap| {
        let options = file.and(json!({ "expertMemory": size, "draftModel": { "totalBytes": bytes.len() }, "prefixCacheBudgetBytes": 0 }));
        load_from(&mut Streams::of(&[&bytes, &bytes]), cap, &options).unwrap()
    };
    // Its passes are longer with a draft, so it takes more than alone.
    let others = sizes.others(load(sizes.min_budget, u64::MAX).takes);
    // A limit that leaves `beside` bytes.
    let with_draft = |size, beside| load(size, others + size + beside);
    let loaded = with_draft(2 * GIB, 0);
    assert_drafts(&loaded);
    assert_eq!(2 * GIB - budget(&loaded), takes, "what the same model takes alone");
    assert_eq!(2 * GIB - budget(&with_draft(2 * GIB, 100)), takes - 100, "what the limit leaves goes first");
    assert_eq!(budget(&with_draft(2 * GIB, takes)), 2 * GIB);

    let least = with_draft(sizes.min_budget, 0);
    assert_eq!(refused_draft(&least), Kind::CpuMemoryExceeded);
    assert_eq!(budget(&least), sizes.min_budget);
}

#[test]
fn regression_the_prefix_cache_beside_resident_experts_is_inside_the_limit() {
    // regression: a model that took all of the limit got a cache of 1 GiB more.
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let asked = json!({ "prefixCacheBudgetBytes": GIB });
    let all = json!({ "expertMemory": "all", "prefixCacheBudgetBytes": GIB });
    for options in [json!({}), asked.clone(), file.and(json!({})), file.and(all)] {
        for left in [0, 100] {
            let loaded = loaded(&bytes, takes + left, &options).unwrap();
            assert!(loaded.paged().is_none(), "{options}");
            assert_cache(&loaded, left, &options.to_string());
        }
    }
    // One that was asked for pages the experts, when there is a file.
    let options = file.and(asked);
    assert!(loaded(&bytes, takes + GIB, &options).unwrap().paged().is_none());
    let paged = on(INEXACT, || loaded(&bytes, takes + GIB - 1, &options)).unwrap();
    assert_eq!(budget(&paged), sizes.memory_bytes - 1);
    assert_cache(&paged, GIB, "all that was asked for");
}

#[test]
fn regression_the_experts_that_auto_pages_may_be_over_the_limit() {
    // regression: GLM 4.5 Air had 23 GiB for its experts and left 18 GiB of the machine unused.
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let least = sizes.least(takes);
    let auto = |limits, cap| on(limits, || loaded(&bytes, cap, &file.and(json!({}))));

    let plenty = auto(with_left(u64::MAX), least + 100).unwrap();
    assert_eq!(budget(&plenty), sizes.max_budget(), "no more than all of them can use");
    assert_cache(&plenty, 100, "the limit holds for what is not given back");
    assert_eq!(refusal(auto(with_left(u64::MAX), least - 1)).kind, Kind::CpuMemoryExceeded);
    assert!(auto(with_left(u64::MAX), takes).unwrap().paged().is_none());

    // Half of what is left is the reserve.
    let room = takes - 1;
    let some = auto(with_left(2 * room), least + 100).unwrap();
    assert!(budget(&some) > sizes.min_budget + 100, "{}", budget(&some));
    assert_cache(&some, 100, "beside less room");
    assert!(sizes.others(takes) + budget(&some) + 100 <= room, "all of it fits the machine");

    for limits in [INEXACT, Limits { available: None, ..INEXACT }, Limits { available: None, exact: true, ..INEXACT }] {
        let kept = auto(limits, least + 100).unwrap();
        assert!(budget(&kept) <= sizes.min_budget + 100, "{limits:?}: {}", budget(&kept));
    }
}

#[test]
fn regression_a_prefix_cache_that_was_asked_for_beside_experts_over_the_limit_is_inside_it() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let cap = sizes.least(takes) + GIB;
    let paged = loaded(&bytes, cap, &file.and(json!({ "prefixCacheBudgetBytes": GIB }))).unwrap();
    assert_eq!(budget(&paged), sizes.max_budget());
    assert_cache(&paged, GIB, "all that was asked for");
    let kept = sizes.others(takes) + budget(&paged) - paged.paged().unwrap().spare_bytes();
    assert!(kept + GIB <= cap, "{kept} bytes are never given back");
}

#[test]
fn regression_a_draft_beside_experts_over_the_limit_is_inside_it() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let options = file.and(json!({ "draftModel": { "totalBytes": bytes.len() } }));
    let with_draft = |cap| load_from(&mut Streams::of(&[&bytes, &bytes]), cap, &options).unwrap();
    let least = sizes.least(with_draft(u64::MAX).takes);
    let both = with_draft(least + takes);
    assert_drafts(&both);
    assert_cache(&both, 0, "the draft goes before a cache of the default size");
    assert_eq!(budget(&both), sizes.max_budget(), "the machine has room for both");
    let over = with_draft(least + takes - 1);
    assert_eq!(refused_draft(&over), Kind::CpuMemoryExceeded);
    assert_eq!(budget(&over), sizes.max_budget());
}

#[test]
fn regression_a_draft_beside_resident_experts_is_inside_the_limit() {
    // regression: it was given the whole limit a second time.
    let (bytes, _, takes) = moe();
    let options = json!({ "draftModel": { "totalBytes": bytes.len() } });
    let with_draft = |cap| load_from(&mut Streams::of(&[&bytes, &bytes]), cap, &options).unwrap();
    let target = with_draft(u64::MAX).takes;
    let both = with_draft(target + takes);
    assert_drafts(&both);
    assert_cache(&both, 0, "the draft goes before a cache of the default size");
    for cap in [target, target + takes - 1] {
        assert_eq!(refused_draft(&with_draft(cap)), Kind::CpuMemoryExceeded, "{cap}");
    }
}

#[test]
fn what_is_free_counts_for_a_load_from_a_file() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    LIMITS.set(with_left(takes));
    // The host's limit is the only one for a model without a file, and for `all`.
    let streamed = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    let read = loaded(&bytes, u64::MAX, &file.and(json!({}))).unwrap();
    let asked = loaded(&bytes, u64::MAX, &file.and(json!({ "expertMemory": "all" }))).unwrap();
    LIMITS.set(with_left(u64::MAX));
    assert!(streamed.paged().is_none() && asked.paged().is_none());
    assert_eq!(budget(&read), sizes.min_budget, "half of what is free is left for other programs");
}

#[test]
fn a_loaded_model_leaves_others_the_reserve_it_was_loaded_with() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    // One byte short of all of it. Half of what is free is less than 2 GiB: that is the reserve.
    let reserve = takes - 1;
    assert!(reserve < 2 * GIB);
    LIMITS.set(with_left(2 * reserve));
    let loaded = loaded(&bytes, u64::MAX, &file.and(json!({}))).unwrap();
    LIMITS.set(with_left(u64::MAX));
    // The model's own thread looks once a second, and only a test that fails waits for all of this.
    let wait_for = |bytes: u64, what: &str| {
        let start = Instant::now();
        while budget(&loaded) != bytes {
            assert!(start.elapsed() < Duration::from_secs(60), "{what}: {}, and not {bytes}", budget(&loaded));
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let (least, planned) = (sizes.min_budget, budget(&loaded));
    let part = (least + planned) / 2;
    assert!(least < part && part < planned);
    let available = AVAILABLE.with(Arc::clone);
    // No expert is in memory yet, so what they may take is what is available less the reserve.
    available.store(reserve + part, SeqCst);
    wait_for(part, "others need some of it");
    available.store(0, SeqCst);
    wait_for(least, "others need all of it");
    available.store(u64::MAX, SeqCst);
    wait_for(planned, "and leave");
}
