//! Where a load onto the CPU puts the experts of a model that has some: all in memory, or read
//! from the model's file when a token needs them. The rule is `bfi_runtime::place_experts`, the
//! one bfi's own engine goes by; here is what is particular to a host with a memory limit of its
//! own. The limit is for what a model keeps, its prefix cache and draft model included. What
//! experts that are read from disk give back may be over it.

use bfi_models::ExpertSizes;
#[cfg(not(target_arch = "wasm32"))]
use bfi_models::{ExpertBudget, StreamLoader};
use bfi_runtime::Experts;
#[cfg(not(target_arch = "wasm32"))]
use bfi_runtime::{format_bytes, place_experts, ExpertMemory, HostPlan, Limits, MemoryRefusal, Place};

#[cfg(not(target_arch = "wasm32"))]
use crate::errors::{classify, error, EngineError, Kind};
use crate::load_options::LoadOptions;

/// What this process says, where `load` is not told. `pub(crate)` for [`crate::fit`], which
/// places experts by the same rule.
#[cfg(all(not(target_arch = "wasm32"), not(test)))]
pub(crate) mod process {
    use bfi_runtime::{ExpertMemory, Limits};

    pub(crate) fn setting() -> anyhow::Result<ExpertMemory> {
        ExpertMemory::from_env()
    }

    pub(crate) fn limits() -> Limits {
        Limits::now()
    }

    /// Says what is available for as long as a model is loaded, on whichever thread asks.
    pub(super) fn available_later() -> impl Fn() -> Option<u64> + Send + Sync + 'static {
        bfi_core::available_memory_bytes
    }
}

/// What a test says instead: no setting, and a machine of its own with memory in plenty.
#[cfg(all(not(target_arch = "wasm32"), test))]
pub(crate) mod process {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::sync::Arc;

    use bfi_runtime::{ExpertMemory, Limits};

    /// A machine with `bytes` available.
    pub(crate) const fn with_left(bytes: u64) -> Limits {
        Limits { total: u64::MAX, budget: u64::MAX, available: Some(bytes), exact: true }
    }

    /// A machine that says too much is available: the host's limit holds for the experts too.
    pub(crate) const INEXACT: Limits = Limits { exact: false, ..with_left(u64::MAX) };

    /// What `load` makes on the machine of `limits`.
    pub(crate) fn on<T>(limits: Limits, load: impl FnOnce() -> T) -> T {
        let before = LIMITS.replace(limits);
        let loaded = load();
        LIMITS.set(before);
        loaded
    }

    thread_local! {
        /// The memory there is, for what this thread loads.
        pub(crate) static LIMITS: Cell<Limits> = const { Cell::new(with_left(u64::MAX)) };
        /// What is available later to a model that this thread loaded.
        pub(crate) static AVAILABLE: Arc<AtomicU64> = Arc::new(AtomicU64::new(u64::MAX));
    }

    pub(crate) fn setting() -> anyhow::Result<ExpertMemory> {
        Ok(ExpertMemory::Auto)
    }

    pub(crate) fn limits() -> Limits {
        LIMITS.get()
    }

    pub(super) fn available_later() -> impl Fn() -> Option<u64> + Send + Sync + 'static {
        let available = AVAILABLE.with(Arc::clone);
        move || Some(available.load(SeqCst))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn setting(opts: &LoadOptions) -> Result<ExpertMemory, EngineError> {
    match opts.asked_expert_memory()? {
        Some(asked) => Ok(asked),
        None => process::setting().map_err(|e| classify(Kind::LoadFailed, &e)),
    }
}

/// Why the memory error of a model that has only a stream could be avoided, when a file would
/// help: `need` bytes hold all of it, and it may take `cap`. A draft has no file, and `all` never
/// reads from one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn would_page(opts: &LoadOptions, sizes: &ExpertSizes, need: u64, cap: u64) -> Option<&'static str> {
    let all = matches!(setting(opts), Ok(ExpertMemory::All));
    let helps = !all && !opts.is_draft && sizes.least(need) <= cap;
    helps.then_some("with modelPath, the path of the model's file, its experts could be read from disk")
}

/// No file is read here.
#[cfg(target_arch = "wasm32")]
pub(crate) fn would_page(_: &LoadOptions, _: &ExpertSizes, _: u64, _: u64) -> Option<&'static str> {
    None
}

/// The memory of a model with experts, and what shares it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Room {
    /// What it takes with every expert in memory, and no prefix cache.
    need: u64,
    /// The most the host lets it keep, with its prefix cache and its draft model.
    cap: u64,
    /// The largest prefix cache: the one that was asked for, or the default one.
    cache: u64,
    /// It was asked for. The default size is a limit that nobody chose.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    cache_asked: bool,
    /// What a draft model is expected to take.
    draft: u64,
}

/// Where the experts are, and what the others got.
pub(crate) struct Settled {
    pub(crate) experts: Experts,
    /// The size of the prefix cache.
    pub(crate) prefix_cache: u64,
    /// What is left beside all of it: a draft model's.
    pub(crate) left: Left,
    /// What a long pass takes before paged experts lend it memory: the part of that which the
    /// machine has too, for a stated size and the host's limit say nothing of the machine. Of
    /// experts in memory it is the same as `left`.
    pub(crate) left_to_passes: Left,
}

/// What a model takes beside its prefix cache and its draft.
struct Held {
    /// With its experts, as many as may be in memory.
    now: u64,
    /// What of that it never gives back: beside the least it runs in, the buffers of all readers.
    least: u64,
    /// The most `now` may be, with the prefix cache and the draft.
    room: u64,
    /// The machine's room for all of it.
    machine: u64,
}

/// The memory a model with experts leaves to a draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Left {
    /// Nobody has it.
    free: u64,
    /// What the host's limit leaves beside the memory that is never given back.
    limit: u64,
}

impl Left {
    #[cfg(test)]
    pub(crate) fn of(free: u64, limit: u64) -> Self {
        Self { free, limit }
    }

    /// The most a draft may take, `spare` of it from experts that can do without.
    pub(crate) fn most(self, spare: u64) -> u64 {
        self.free.saturating_add(spare).min(self.limit)
    }

    /// What the experts give up for a draft, or a long pass, that takes `bytes`.
    pub(crate) fn missing(self, bytes: u64) -> u64 {
        bytes.saturating_sub(self.free)
    }
}

impl Room {
    /// Of a model that takes `need` bytes, `weights` of them its weights, under `opts`.
    pub(crate) fn new(opts: &LoadOptions, need: u64, weights: u64, cap: u64) -> Self {
        // Its header comes after this model. It is the smaller of the two, so beside its weights
        // it takes no more than this one does.
        let draft = opts.draft_model.map_or(0, |draft| (draft.total_bytes as u64).saturating_add(need.saturating_sub(weights)));
        let (cache, cache_asked) = (opts.prefix_cache_bytes() as u64, opts.prefix_cache_bytes.is_some());
        Self { need, cap, cache, cache_asked, draft }
    }

    /// What a load expects beside the model itself: its draft, and its prefix cache when one was
    /// asked for (the default size is a limit that nobody chose). The placement of the experts is
    /// planned with this much spoken for ([`place_experts`]'s `planned`), by `from_file` and by
    /// [`crate::fit`] alike.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn planned_beside(&self) -> u64 {
        self.draft.saturating_add(if self.cache_asked { self.cache } else { 0 })
    }

    /// What a draft model is expected to take (its file and what the model takes beside its
    /// weights): nothing without one.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn draft(&self) -> u64 {
        self.draft
    }

    /// Every expert in memory.
    pub(crate) fn resident(self, sizes: &ExpertSizes) -> Settled {
        let experts = Experts::Resident { file_bytes: sizes.total_bytes, token_bytes: sizes.token_bytes };
        // Its longer passes are optional and small beside it, so none asks what the machine has.
        self.settled(experts, Held { now: self.need, least: self.need, room: self.cap, machine: self.cap }, self.cache)
    }

    /// A model that takes what `held` says with its `experts`, and a prefix cache of at most
    /// `cache`: it can shrink and a draft model cannot, so it gets what that leaves.
    fn settled(self, experts: Experts, held: Held, cache: u64) -> Settled {
        let free = held.room.saturating_sub(held.now);
        let limit = self.cap.saturating_sub(held.least);
        let prefix_cache = cache.min(free.min(limit).saturating_sub(self.draft));
        let left = Left { free: free - prefix_cache, limit: limit - prefix_cache };
        let machine = held.machine.saturating_sub(held.now).saturating_sub(prefix_cache);
        Settled { experts, prefix_cache, left, left_to_passes: Left { free: left.free.min(machine), ..left } }
    }

    /// `bytes` for experts that are read from disk, and the largest prefix cache beside them.
    /// The default cache has no part in what `auto` planned, so there it takes some of `bytes`: no
    /// more than half of what the experts can do without, for a cache that is hit saves a prompt
    /// and each expert that is not saves a read.
    #[cfg(not(target_arch = "wasm32"))]
    fn divided(self, sizes: &ExpertSizes, setting: ExpertMemory, bytes: u64) -> (u64, u64) {
        if self.cache_asked || matches!(setting, ExpertMemory::Bytes(_)) {
            return (bytes, self.cache);
        }
        let cache = self.cache.min(bytes.saturating_sub(sizes.min_budget) / 2);
        (bytes - cache, cache)
    }

    /// What the model holds with a `budget` for experts that are read from disk, which can do
    /// without `spare` of it. Only those of `auto` give memory back to other programs, so only
    /// they may be over the limit.
    #[cfg(not(target_arch = "wasm32"))]
    fn held(self, sizes: &ExpertSizes, setting: ExpertMemory, limits: Limits, (budget, spare): (u64, u64)) -> Held {
        let room = match setting {
            ExpertMemory::Auto => limits.paged_room(self.cap).max(self.cap),
            _ => self.cap,
        };
        let now = sizes.others(self.need).saturating_add(budget);
        // Without a limit of the host's, that is the machine's room.
        Held { now, least: now.saturating_sub(spare), room, machine: limits.paged_room(u64::MAX) }
    }
}

/// Put the experts of `loader`'s model where the setting says, inside `room`; `None` when there
/// is no `file` to read them from.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn from_file(
    opts: &LoadOptions,
    file: Option<&bfi_gguf::GgufFile>,
    loader: &mut StreamLoader,
    sizes: &ExpertSizes,
    room: Room,
) -> Result<Option<Settled>, EngineError> {
    let Some(file) = file else {
        return match opts.asked_expert_memory()? {
            Some(ExpertMemory::Bytes(_)) => Err(error(
                Kind::LoadFailed,
                "expertMemory: a size needs modelPath too, the path of the model's file: a stream cannot be read again",
            )),
            _ => Ok(None),
        };
    };
    let setting = setting(opts)?;
    // A draft that finds no room is refused later, and the model runs without it.
    let planned = room.planned_beside();
    let limits = process::limits();
    let plan = HostPlan { load: room.need, planned, cap: room.cap, limits };
    let Place::Disk(bytes) = place_experts(setting, sizes, plan).map_err(refused)? else {
        return Ok(Some(room.resident(sizes)));
    };
    let (budget, cache) = room.divided(sizes, setting, bytes);
    // What all of the experts could not use stays free. A stated size stays what it is.
    let budget = if setting == ExpertMemory::Auto { budget.min(sizes.max_budget()) } else { budget };
    let shared = ExpertBudget::new(budget, setting.keep_free(limits), process::available_later());
    let stats = loader.page_experts(file, shared).map_err(|e| classify(Kind::LoadFailed, &e))?;
    let held = room.held(sizes, setting, limits, (budget, stats.spare_bytes()));
    let experts = Experts::Paged { file_bytes: sizes.total_bytes, memory_bytes: sizes.memory_bytes, stats };
    Ok(Some(room.settled(experts, held, cache)))
}

/// The refusal in the words of a host whose settings are options of `load`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn refused(why: MemoryRefusal) -> EngineError {
    let said = match why {
        MemoryRefusal::NotEvenPaged { needs, may_take } => format!(
            "the model does not fit, not even with its experts read from disk: that needs {}, and it may take {} now; \
             a lower kvBudgetBytes takes less",
            format_bytes(needs),
            format_bytes(may_take)
        ),
        MemoryRefusal::OverCap { .. } => format!("{why}; a lower kvBudgetBytes takes less"),
        MemoryRefusal::TooFew { .. } => format!("expertMemory: {why}"),
    };
    error(Kind::CpuMemoryExceeded, said)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use serde_json::json;

    use super::*;

    const GIB: u64 = 1 << 30;

    fn sizes() -> ExpertSizes {
        let header = bfi_gguf::ModelHeader::from_bytes(&crate::test_support::header_fixture::moe_gguf()).unwrap();
        ExpertSizes::of(&header).unwrap().expect("a model with experts")
    }

    #[test]
    fn the_prefix_cache_and_a_draft_have_their_place_inside_the_limit() {
        let sizes = sizes();
        let of = |cap, cache, draft| {
            let settled = Room { need: 2 * GIB, cap, cache, cache_asked: true, draft }.resident(&sizes);
            (settled.prefix_cache, settled.left.most(0))
        };
        assert_eq!(of(4 * GIB, GIB, 0), (GIB, GIB));
        assert_eq!(of(2 * GIB + 100, GIB, 0), (100, 0));
        assert_eq!(of(2 * GIB, GIB, 0), (0, 0));
        assert_eq!(of(3 * GIB, GIB, 100), (GIB - 100, 100), "the cache shrinks for the draft");
        assert_eq!(of(2 * GIB + 50, GIB, 100), (0, 50));
    }

    #[test]
    fn regression_the_buffers_of_all_readers_are_inside_the_limit() {
        // regression: only one was counted, and the prefix cache took the place of the others.
        let sizes = sizes();
        let (need, buffers) = (GIB + sizes.memory_bytes, 700);
        let least = GIB + sizes.min_budget;
        let room = Room { need, cap: least + buffers + 100, cache: GIB, cache_asked: true, draft: 0 };
        let budget = sizes.min_budget + buffers + GIB;
        let held = room.held(&sizes, ExpertMemory::Auto, process::with_left(u64::MAX), (budget, GIB));
        assert_eq!((held.now, held.least), (GIB + budget, least + buffers));
        let experts = Experts::Resident { file_bytes: 0, token_bytes: 0 };
        let settled = room.settled(experts, held, GIB);
        assert_eq!((settled.prefix_cache, settled.left.most(u64::MAX)), (100, 0));
    }

    #[test]
    fn a_draft_is_expected_to_take_its_file_and_what_the_model_takes_beside_its_weights() {
        let opts = LoadOptions::from_json(Some(&json!({ "draftModel": { "totalBytes": 1000 }, "prefixCacheBudgetBytes": 7 })));
        let room = Room::new(&opts, 500, 400, GIB);
        assert_eq!((room.draft, room.cache, room.cache_asked), (1100, 7, true));
        let room = Room::new(&LoadOptions::default(), 500, 400, GIB);
        assert_eq!((room.draft, room.cache_asked), (0, false));
    }

    #[test]
    fn the_default_prefix_cache_shares_with_paged_experts() {
        let sizes = sizes();
        let least = sizes.min_budget;
        let of = |setting, bytes, cache, cache_asked| {
            Room { need: 2 * GIB + sizes.memory_bytes, cap: 4 * GIB, cache, cache_asked, draft: 0 }.divided(&sizes, setting, bytes)
        };
        // The experts keep half of what they could do without.
        assert_eq!(of(ExpertMemory::Auto, least + GIB, GIB, false), (least + GIB / 2, GIB / 2));
        assert_eq!(of(ExpertMemory::Auto, least + GIB, 100, false), (least + GIB - 100, 100));
        assert_eq!(of(ExpertMemory::Auto, least, GIB, false), (least, 0));
        // The plan has counted one that was asked for, and a stated size stays what it is.
        assert_eq!(of(ExpertMemory::Auto, least + GIB, GIB, true), (least + GIB, GIB));
        assert_eq!(of(ExpertMemory::Bytes(GIB), GIB, GIB, false), (GIB, GIB));
    }

    #[test]
    fn a_path_is_recommended_only_when_it_helps() {
        let sizes = sizes();
        let need = GIB + sizes.memory_bytes;
        let least = GIB + sizes.min_budget;
        let hint = |opts: &LoadOptions, cap| would_page(opts, &sizes, need, cap);
        let opts = LoadOptions::default();
        assert!(hint(&opts, least).is_some_and(|hint| hint.contains("modelPath")));
        assert_eq!(hint(&opts, least - 1), None);
        // regression: a draft, which takes no path, and `all`, which never pages, got it too.
        assert_eq!(hint(&opts.for_draft(), least), None);
        assert_eq!(hint(&LoadOptions { expert_memory: Some("all".into()), ..opts }, least), None);
    }

    #[test]
    fn a_refusal_names_no_setting_of_another_host() {
        for why in [MemoryRefusal::NotEvenPaged { needs: 3 * GIB, may_take: GIB }, MemoryRefusal::OverCap { needs: 3 * GIB, cap: GIB }] {
            let e = refused(why).to_string();
            assert!(e.starts_with("cpu_memory_exceeded: ") && e.contains("3.00 GiB") && e.contains("1.00 GiB"), "{e}");
            assert!(!e.contains("BFI_EXPERT_MEMORY"), "{e}");
        }
    }
}
