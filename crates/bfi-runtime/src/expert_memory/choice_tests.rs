use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

use super::*;
use crate::engine::{Engine, LoraDir, SpecDraft};
use crate::expert_memory::{limits::RESERVE_BYTES, Experts};
use crate::fit::header_fixture::{gguf, moe_gguf, sizes as dimensions};
use crate::SampleParams;

#[path = "room_tests.rs"]
mod room;
#[path = "shared_tests.rs"]
mod shared;

const GIB: u64 = 1 << 30;
/// A byte for each token of a pass.
const PASS: StepMemory = StepMemory { per_token: 1, fixed: 0, per_position: 0, most_copied: 0 };
/// The K/V rows a state has ahead of the tokens that are planned for ([`kv_rows`]).
const AHEAD: u64 = PLANNED_CONTEXT as u64 / 8;

thread_local! {
    /// The memory there is, for what this thread loads and asks.
    pub(crate) static GIVEN: Cell<Option<Limits>> = const { Cell::new(None) };
    /// What is available later to a model that this thread loaded: plenty, until a test says less.
    pub(crate) static AVAILABLE: Arc<AtomicU64> = Arc::new(AtomicU64::new(u64::MAX));
}

/// Run `load` in a machine of these `limits`. The machine before it is back afterwards, also when
/// `load` panics.
fn within<T>(limits: Limits, load: impl FnOnce() -> T) -> T {
    struct Restore(Option<Limits>);
    impl Drop for Restore {
        fn drop(&mut self) {
            GIVEN.set(self.0);
        }
    }
    let _restore = Restore(GIVEN.replace(Some(limits)));
    load()
}

/// [`moe_gguf`] on disk, and what it takes.
struct Toy {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    sizes: ExpertSizes,
    takes: Takes,
}

impl Toy {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("moe.gguf");
        std::fs::write(&path, moe_gguf()).unwrap();
        Self { _dir: dir, path, sizes: sizes(), takes: takes(&header(), &EngineOptions::default()) }
    }

    fn load(&self, limits: Limits) -> Result<Engine> {
        within(limits, || Engine::load_with(&self.path, EngineOptions::default()))
    }
}

/// [`moe_gguf`]'s file, and its engine in a machine that is one byte short of all of it.
pub(crate) fn engine_that_pages() -> (impl Sized, Engine) {
    let toy = Toy::new();
    let engine = toy.load(with_room(toy.takes.whole() - 1)).unwrap();
    (toy, engine)
}

fn header() -> ModelHeader {
    ModelHeader::from_bytes(&moe_gguf()).unwrap()
}

fn dense_gguf() -> Vec<u8> {
    gguf("qwen3", &dimensions([1, 32, 2, 1, 16]), None)
}

fn sizes() -> ExpertSizes {
    ExpertSizes::of(&header()).unwrap().expect("a model with experts")
}

fn takes(header: &ModelHeader, options: &EngineOptions) -> Takes {
    Takes::of(header, options).unwrap()
}

/// A large machine whose available memory leaves a model `room`, the reserve taken off.
fn with_room(room: u64) -> Limits {
    with_left(room + room.min(RESERVE_BYTES))
}

/// A large machine with only `available` left.
fn with_left(available: u64) -> Limits {
    Limits { total: 1 << 60, budget: 3 << 58, available: Some(available), exact: true }
}

#[test]
fn a_model_may_take_what_is_available_less_a_reserve() {
    let room = |budget, available| Limits { total: 64 * GIB, budget, available, exact: true }.room();
    assert_eq!(room(48 * GIB, Some(40 * GIB)), 38 * GIB);
    assert_eq!(room(48 * GIB, None), 24 * GIB, "a system that does not say has not said there is plenty");
    assert_eq!([1, GIB, 50 * GIB].map(|room| with_room(room).room()), [1, GIB, 50 * GIB]);
}

#[test]
fn regression_what_is_known_to_be_available_is_not_cut_to_the_machines_share() {
    // regression: a 50 GiB model was read from disk on a 64 GiB PC with 58 GiB available.
    let limits = Limits { total: 64 * GIB, budget: 48 * GIB, available: Some(58 * GIB), exact: true };
    let sizes = sizes();
    let takes = Takes { load: 50 * GIB, planned: GIB, kept: 1, pass: PASS };
    assert_eq!((limits.room(), auto(&sizes, takes, limits)), (56 * GIB, Ok(Place::Memory)));
}

#[test]
fn regression_the_reserve_leaves_a_small_machine_half_of_what_it_has() {
    // regression: with 2 GiB or less available there was no room for any model with experts.
    let room = |available| with_left(available).room();
    assert_eq!([room(4 * GIB), room(2 * GIB), room(GIB), room(0)], [2 * GIB, GIB, GIB / 2, 0]);
}

#[test]
fn auto_keeps_experts_in_memory_only_when_the_whole_model_fits() {
    let sizes = sizes();
    let takes = Takes { load: 10 * GIB + sizes.memory_bytes, planned: GIB, kept: 1, pass: PASS };
    let whole = takes.whole();
    assert_eq!(auto(&sizes, takes, with_room(whole)).unwrap(), Place::Memory);
    assert_eq!(auto(&sizes, takes, with_room(whole - 1)).unwrap(), Place::Disk(sizes.memory_bytes - 1), "what the others leave");
    let least = 11 * GIB + sizes.min_budget;
    assert_eq!(auto(&sizes, takes, with_room(least)).unwrap(), Place::Disk(sizes.min_budget));
}

#[test]
fn regression_only_what_the_load_takes_refuses_it() {
    // regression: a planned conversation, a prefix cache and the reserve did too.
    let sizes = sizes();
    let takes = Takes { load: 10 * GIB + sizes.memory_bytes, planned: 50 * GIB, kept: 1, pass: PASS };
    let least = 10 * GIB + sizes.min_budget;
    let paged = Place::Disk(sizes.min_budget);
    assert_eq!(auto(&sizes, takes, with_left(least)), Ok(paged));
    let refused = auto(&sizes, takes, with_left(least - 1)).unwrap_err();
    assert_eq!(refused, MemoryRefusal::NotEvenPaged { needs: least, may_take: least - 1 });
    let refused = refused.to_string();
    assert!(refused.contains(&format!("needs {}", format_bytes(least))) && refused.contains("BFI_EXPERT_MEMORY"), "{refused}");
    // Of a machine that does not say what is left, all of its share.
    let silent = |budget| auto(&sizes, takes, Limits { total: 1 << 60, budget, available: None, exact: true });
    assert!(silent(least).is_ok() && silent(least - 1).is_err());
}

#[test]
fn a_size_too_small_is_refused_with_both_sizes() {
    let sizes = sizes();
    assert_eq!(stated(&sizes, sizes.min_budget), Ok(Place::Disk(sizes.min_budget)));
    let refused = stated(&sizes, 7).unwrap_err().to_string();
    assert!(refused.starts_with("7 bytes") && refused.ends_with(&format!("need {} bytes", sizes.min_budget)), "{refused}");
}

#[test]
fn everything_a_load_takes_is_counted() {
    let header = header();
    let plain = EngineOptions { prefix_cache_bytes: 0, ..EngineOptions::default() };
    let alone = takes(&header, &plain);
    // The toy is trained on 32,768 tokens, so the K/V has all its rows ahead of the planned ones.
    let at = |n_ctx| FitShape::from_header(&header, n_ctx).unwrap();
    let ahead = AHEAD * alone.kept;
    assert_eq!((alone.load, alone.whole()), (at(0).rss_bytes(), at(PLANNED_CONTEXT).rss_bytes() + ahead));
    // K and V of 16 values; in the pass a row of 32, and what a layer holds beside it.
    let step = bfi_models::step_memory(&header, bfi_models::kv_cache::kv_dtype()).unwrap();
    assert_eq!((alone.kept, alone.pass.per_token), (2 * kv_cache::row_bytes(kv_cache::kv_dtype(), 1, 16), 32 * 4 + step.per_token));

    let toy = Toy::new();
    let drafted = EngineOptions { spec_draft: Some(SpecDraft { path: toy.path.clone(), draft_len: 4 }), ..plain };
    let both = takes(&header, &drafted);
    assert_eq!((both.load, both.whole()), (alone.load + at(0).weights, alone.whole() + at(PLANNED_CONTEXT).weights_and_kv() + ahead));
    assert_eq!((both.kept, both.pass), (2 * alone.kept, alone.pass), "a token is kept by both, and one runs at a time");
}

#[test]
fn what_a_layer_holds_is_the_loads_or_the_passs() {
    let mut keys = dimensions([2, 16, 4, 1, 24]).to_vec();
    keys.extend([("attention.key_length_mla", 12), ("attention.value_length_mla", 8), ("attention.kv_lora_rank", 16)]);
    keys.extend([("rope.dimension_count", 8), ("leading_dense_block_count", 2)]);
    let header = ModelHeader::from_bytes(&gguf("deepseek2", &keys, None)).unwrap();
    let step = bfi_models::step_memory(&header, bfi_models::kv_cache::kv_dtype()).unwrap();
    assert!(step.fixed > 0 && step.per_token > 0, "{step:?}");
    let takes = takes(&header, &EngineOptions::default());
    assert_eq!(takes.pass.per_token, 16 * 4 + step.per_token);
    let without = FitShape { step: Default::default(), ..FitShape::from_header(&header, 0).unwrap() };
    assert_eq!(takes.load, without.rss_bytes() + step.fixed);
}

#[test]
fn regression_the_copy_of_a_packed_cache_is_not_of_the_pass() {
    // regression: a pass was said to hold a row of the copy for each of its own tokens, and none
    // for those of the passes before it.
    let header = ModelHeader::from_bytes(&gguf("qwen3", &dimensions([1, 64, 2, 1, 32]), None)).unwrap();
    for kv_dtype in [DType::F16, DType::Q8_0] {
        let step = bfi_models::step_memory(&header, kv_dtype).unwrap();
        assert!(step.per_position > 0, "{kv_dtype:?}: {step:?}");
        let takes = Takes::of_as(&header, &EngineOptions::default(), kv_dtype).unwrap();
        assert_eq!(takes.pass, StepMemory { per_token: 64 * 4 + step.per_token, fixed: 0, ..step }, "{kv_dtype:?}");
        assert_eq!(takes.kept, 2 * kv_cache::row_bytes(kv_dtype, 1, 32), "{kv_dtype:?}");
        let whole = FitShape::from_header_as(&header, PLANNED_CONTEXT, kv_dtype).unwrap().rss_bytes();
        assert_eq!(takes.whole(), whole + AHEAD * takes.kept, "{kv_dtype:?}: the plan has the copy of the whole context");
    }
}

#[test]
fn regression_a_prefix_cache_is_counted_only_at_a_size_that_was_asked_for() {
    // regression: the default size, a limit, was counted as if it was in use.
    let header = header();
    let with = |prefix_cache_bytes| takes(&header, &EngineOptions { prefix_cache_bytes, ..EngineOptions::default() });
    let none = with(0);
    assert_eq!(takes(&header, &EngineOptions::default()), none);
    assert_eq!(with(1000), Takes { planned: none.planned + 1000, ..none });
}

#[test]
fn a_long_context_is_planned_for_its_first_part() {
    let mut header = header();
    let need = |header: &ModelHeader| takes(header, &EngineOptions::default()).whole();
    let planned = need(&header);
    header.metadata.insert("qwen3moe.context_length".into(), bfi_gguf::MetaValue::U32(262_144));
    assert_eq!(need(&header), planned);
    header.metadata.insert("qwen3moe.context_length".into(), bfi_gguf::MetaValue::U32(1024));
    assert!(need(&header) < planned);
}

#[test]
fn a_model_without_experts_has_no_place_for_them() {
    let dense = ModelHeader::from_bytes(&dense_gguf()).unwrap();
    assert!(choose(&dense, &EngineOptions::default()).unwrap().is_none());
}

#[test]
fn a_load_pages_what_has_no_room_and_answers_the_same() {
    let toy = Toy::new();
    let (sizes, takes) = (&toy.sizes, toy.takes);
    let run = |limits| {
        let mut engine = toy.load(limits).unwrap();
        let said = engine.generate("abc", SampleParams { max_tokens: 4, ..SampleParams::default() }).unwrap();
        (said, engine.experts().cloned().expect("a model with experts"))
    };
    let (want, resident) = run(with_room(takes.whole()));
    assert!(matches!(resident, Experts::Resident { .. }), "{resident:?}");
    for (limits, budget) in [(with_room(takes.whole() - 1), sizes.memory_bytes - 1), (with_left(sizes.least(takes.load)), sizes.min_budget)] {
        let (got, paged) = run(limits);
        let Experts::Paged { stats, .. } = &paged else { panic!("{limits:?}: {paged:?}") };
        let used = stats.now();
        assert_eq!((got.as_str(), used.budget_bytes), (want.as_str(), budget), "{limits:?}");
        assert!(used.bytes_read > 0 && used.peak_bytes <= budget, "{used:?}");
    }
    let refused = toy.load(with_left(sizes.least(takes.load) - 1)).err().expect("no room, not even paged");
    let why = refused.downcast_ref::<MemoryRefusal>();
    assert!(matches!(why, Some(MemoryRefusal::NotEvenPaged { .. })), "{refused:#}");
}

/// Whether the model at `path` needs the room of a held one, by whether that pages. The held one
/// has all the memory that is in use.
fn asks(path: &Path, limits: Limits) -> [bool; 2] {
    asks_of(u64::MAX, path, &EngineOptions::default(), limits)
}

/// [`asks`] with `options`, of a held model of `bytes`.
fn asks_of(bytes: u64, path: &Path, options: &EngineOptions, limits: Limits) -> [bool; 2] {
    [false, true].map(|pages| within(limits, || needs_the_room(path, options, HeldModel { pages, bytes })))
}

#[test]
fn a_model_needs_the_room_when_its_load_would_not_keep_every_expert_in_memory() {
    let toy = Toy::new();
    assert_eq!(asks(&toy.path, with_room(toy.takes.whole())), [false; 2]);
    assert_eq!(asks(&toy.path, with_room(toy.takes.whole() - 1)), [true; 2]);
    assert_eq!(asks(Path::new("no such file.gguf"), with_room(1)), [false; 2], "the load says what is wrong");
    let adapted = EngineOptions { lora_adapter: Some(LoraDir::new("lora")), ..EngineOptions::default() };
    assert_eq!(asks_of(u64::MAX, &toy.path, &adapted, with_room(1)), [false; 2], "no model with experts takes an adapter");
}

#[test]
fn regression_a_model_too_large_for_the_machine_does_not_ask_for_room() {
    // regression: each request for it dropped the model that worked.
    let toy = Toy::new();
    let least = toy.sizes.least(toy.takes.load);
    let machine = |total| Limits { total, budget: total / 4 * 3, available: Some(total / 2), exact: true };
    assert_eq!(asks(&toy.path, machine(least)), [true; 2]);
    assert_eq!(asks(&toy.path, machine(least - 1)), [false; 2]);
    assert!(toy.load(machine(least - 1)).is_err(), "and its load is refused");
    let silent = |budget| Limits { total: 1 << 60, budget, available: None, exact: true };
    assert_eq!([silent(least), silent(least - 1)].map(|limits| asks(&toy.path, limits)[0]), [true, false]);
    // By a setting: a size too small is always refused, and all of them never.
    let never = |setting| never_loads(setting, &toy.sizes, toy.takes, 1);
    assert_eq!([ExpertMemory::Bytes(1), ExpertMemory::Bytes(toy.sizes.min_budget), ExpertMemory::All].map(never), [true, false, false]);
}

#[test]
fn regression_a_model_without_experts_needs_the_room_of_one_that_pages() {
    // regression: the model that reads its experts from disk fills the memory, and stayed.
    let toy = Toy::new();
    let dense = toy.path.with_file_name("dense.gguf");
    std::fs::write(&dense, dense_gguf()).unwrap();
    let whole = takes(&ModelHeader::from_bytes(&dense_gguf()).unwrap(), &EngineOptions::default()).whole();
    assert_eq!(asks(&dense, with_room(whole)), [false, false]);
    assert_eq!(asks(&dense, with_room(whole - 1)), [false, true]);
}

#[test]
fn a_hosts_own_limit_is_never_passed_where_the_free_memory_is_not_known_exactly() {
    let sizes = sizes();
    let whole = GIB + sizes.memory_bytes;
    let limits = Limits { exact: false, ..with_room(1 << 50) };
    let in_plenty = |setting, cap| place_experts(setting, &sizes, HostPlan { load: whole, planned: 0, cap, limits });
    let over = |needs| Err(MemoryRefusal::OverCap { needs, cap: needs - 1 });

    assert_eq!(in_plenty(ExpertMemory::Auto, whole), Ok(Place::Memory));
    assert_eq!(in_plenty(ExpertMemory::Auto, whole - 1), Ok(Place::Disk(sizes.memory_bytes - 1)), "the experts' part is inside the limit");
    let least = GIB + sizes.min_budget;
    assert_eq!(in_plenty(ExpertMemory::Auto, least), Ok(Place::Disk(sizes.min_budget)));
    assert_eq!(in_plenty(ExpertMemory::Auto, least - 1), over(least));

    assert_eq!(in_plenty(ExpertMemory::All, whole), Ok(Place::Memory));
    assert_eq!(in_plenty(ExpertMemory::All, whole - 1), over(whole));

    let size = sizes.min_budget + 1;
    assert_eq!(in_plenty(ExpertMemory::Bytes(size), GIB + size), Ok(Place::Disk(size)));
    assert_eq!(in_plenty(ExpertMemory::Bytes(size), GIB + size - 1), over(GIB + size));
    let few = MemoryRefusal::TooFew { asked: 1, needs: sizes.min_budget };
    assert_eq!(in_plenty(ExpertMemory::Bytes(1), 0), Err(few), "a size that never works is said first");

    let said = MemoryRefusal::OverCap { needs: 3 * GIB, cap: 2 * GIB }.to_string();
    assert!(said.contains("needs 3.00 GiB, over the 2.00 GiB this host lets a model take: raise that limit"), "{said}");
}

#[test]
fn regression_experts_that_give_memory_back_may_be_over_a_hosts_limit() {
    // regression: a host that lets a model keep half the RAM left 18 GiB of a 64 GiB PC unused.
    let sizes = sizes();
    let load = GIB + sizes.memory_bytes;
    let least = sizes.least(load);
    let on = |setting, planned, cap, limits| place_experts(setting, &sizes, HostPlan { load, planned, cap, limits });
    let auto = |cap, limits| on(ExpertMemory::Auto, 100, cap, limits);
    let paged = |room| Ok(Place::Disk(room - GIB - 100));

    for room in [load - 1, load + GIB] {
        assert_eq!(auto(least, with_room(room)), paged(room), "what the machine leaves, not the limit");
    }
    assert_eq!(auto(load + 99, with_room(load + GIB)), paged(load + GIB), "whole in memory is never given back");
    assert_eq!(auto(load + 100, with_room(load + GIB)), Ok(Place::Memory));
    let over = |needs| Err(MemoryRefusal::OverCap { needs, cap: needs - 1 });
    assert_eq!(auto(least - 1, with_room(1 << 50)), over(least));

    // Nobody knows what is free, or the figure is too high.
    let plenty = with_room(1 << 50);
    for limits in [Limits { exact: false, ..plenty }, Limits { available: None, ..plenty }] {
        assert_eq!(auto(least + 107, limits), Ok(Place::Disk(sizes.min_budget + 7)), "{limits:?}");
    }

    let size = sizes.min_budget + 1;
    assert_eq!(on(ExpertMemory::Bytes(size), 100, GIB + size, plenty), Ok(Place::Disk(size)));
    assert_eq!(on(ExpertMemory::Bytes(size), 100, GIB + size - 1, plenty), over(GIB + size));
    assert_eq!(on(ExpertMemory::All, 100, load - 1, plenty), over(load));
}

#[test]
fn a_hosts_limit_does_not_add_to_what_is_free() {
    let sizes = sizes();
    let whole = GIB + sizes.memory_bytes;
    let on = |limits| place_experts(ExpertMemory::Auto, &sizes, HostPlan { load: whole, planned: 0, cap: u64::MAX, limits });
    assert_eq!(on(with_room(whole)), Ok(Place::Memory));
    assert_eq!(on(with_room(whole - 1)), Ok(Place::Disk(sizes.memory_bytes - 1)));
    let least = sizes.least(whole);
    assert_eq!(on(with_left(least - 1)), Err(MemoryRefusal::NotEvenPaged { needs: least, may_take: least - 1 }));
}

#[test]
fn what_a_host_plans_beside_a_model_pages_it_and_never_refuses_it() {
    let sizes = sizes();
    let load = GIB + sizes.memory_bytes;
    let limits = Limits { exact: false, ..with_room(1 << 50) };
    let on = |setting, planned, cap| place_experts(setting, &sizes, HostPlan { load, planned, cap, limits });
    assert_eq!(on(ExpertMemory::Auto, 100, load + 100), Ok(Place::Memory));
    assert_eq!(on(ExpertMemory::Auto, 100, load + 99), Ok(Place::Disk(sizes.memory_bytes - 1)), "both have their place");
    assert_eq!(on(ExpertMemory::Auto, 100, sizes.least(load)), Ok(Place::Disk(sizes.min_budget)));
    assert_eq!(on(ExpertMemory::All, 100, load), Ok(Place::Memory));
    let size = sizes.min_budget;
    assert_eq!(on(ExpertMemory::Bytes(size), 100, sizes.least(load)), Ok(Place::Disk(size)));
}

#[test]
fn a_stated_size_is_wanted_beside_what_is_no_expert() {
    let sizes = sizes();
    let whole = GIB + sizes.memory_bytes;
    assert_eq!([ExpertMemory::Auto, ExpertMemory::All].map(|setting| wanted(setting, &sizes, whole)), [whole; 2]);
    assert_eq!(wanted(ExpertMemory::Bytes(5), &sizes, whole), GIB + 5);
}
