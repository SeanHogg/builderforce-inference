//! Whether a model's experts are all in memory or read from disk: the rule for `auto`
//! (`docs/design/moe.md`, "Choosing"), and what of the memory a model takes it counts.
//!
//! A load is refused only for what the load itself takes. What a conversation takes later
//! chooses between memory and disk, and no more than that.

use std::path::Path;

use anyhow::{Context, Result};
use bfi_gguf::ModelHeader;
use bfi_models::{check_header, ExpertSizes};

use super::setting::ExpertMemory;
use super::{Growth, CPU_MEMORY_EXCEEDED};
use crate::engine::{EngineOptions, DEFAULT_PREFIX_CACHE_BYTES};
use crate::fit::{format_bytes, FitShape};

/// Memory left free of what is available, for what other programs take later, but never more
/// than half of it: a small model fits in a small machine. Not measured.
const RESERVE_BYTES: u64 = 2 << 30;

/// The tokens of a conversation that are counted before there is one, or the model's context if
/// that is shorter: a prompt with tools and a few answers. Its K/V is taken only as it grows, so
/// counting a long one would leave most of that memory unused; one that does grow longer takes
/// it from the experts' budget ([`super::Conversation`]).
const PLANNED_CONTEXT: usize = 4_096;

/// Where the experts of a model go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Memory,
    /// The file, through this many bytes of memory.
    Disk(u64),
}

/// A model that was not loaded because of the memory it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MemoryRefusal {
    #[error(
        "the model does not fit, not even with its experts read from disk: that needs {}, and it may take {} now. \
         BFI_EXPERT_MEMORY sets the memory for experts, or loads all of them (all), without this check",
        said(.needs),
        said(.may_take)
    )]
    NotEvenPaged { needs: u64, may_take: u64 },
    #[error("{asked} bytes of memory for experts are too few: one token's experts of one layer need {needs} bytes")]
    TooFew { asked: u64, needs: u64 },
}

impl MemoryRefusal {
    /// The first refusal in `e`'s cause chain.
    pub fn in_chain(e: &anyhow::Error) -> Option<&Self> {
        e.chain().find_map(|cause| cause.downcast_ref::<Self>())
    }

    /// `cpu_memory_exceeded: <refusal>`, the message every host answers a refusal with.
    pub fn refused_message(&self) -> String {
        format!("{CPU_MEMORY_EXCEEDED}: {self}")
    }
}

fn said(bytes: &u64) -> String {
    format_bytes(*bytes)
}

/// The memory there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// All of it.
    total: u64,
    /// The share of it for models, where the system does not say what is available.
    budget: u64,
    /// What nobody uses; `None` where the system does not say.
    available: Option<u64>,
}

impl Limits {
    /// Asked anew each time: a model that was just dropped has left its memory.
    fn now() -> Self {
        #[cfg(test)]
        if let Some(given) = tests::GIVEN.get() {
            return given;
        }
        Self {
            total: bfi_core::total_memory_bytes(),
            budget: bfi_core::memory_budget_bytes(),
            available: bfi_core::available_memory_bytes(),
        }
    }

    /// The memory a model should stay in: what is available, less the reserve. Where the system
    /// does not say, half the budget: other programs may have the rest.
    fn room(self) -> u64 {
        match self.available {
            Some(available) => available - RESERVE_BYTES.min(available / 2),
            None => self.budget / 2,
        }
    }

    /// The memory a load may take before it is refused.
    fn most(self) -> u64 {
        self.available.unwrap_or(self.budget)
    }

    /// The most that could become, were every other program gone.
    fn at_best(self) -> u64 {
        self.available.map_or(self.budget, |_| self.total)
    }
}

/// What a model takes with all of its experts in memory, its draft model included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Takes {
    /// From the load on: the weights, the state that does not grow, the working buffers and the
    /// runtime.
    load: u64,
    /// The conversation that is planned for, and a prefix cache of a size that was asked for.
    planned: u64,
    /// The K/V of one more token.
    kept: u64,
    /// What a pass holds for each of its tokens.
    pass: u64,
}

impl Takes {
    fn of(header: &ModelHeader, options: &EngineOptions) -> Result<Self> {
        let n_ctx = check_header(header)?.trained_ctx.min(PLANNED_CONTEXT);
        let model = FitShape::from_header(header, 0)?;
        let one_token = FitShape { n_ctx: 1, ..model };
        let kept = one_token.kv_cache_bytes();
        let pass = one_token.activations_bytes().saturating_sub(model.activations_bytes());
        // The default size is a limit that nobody chose, and an empty cache takes nothing.
        let cache = if options.prefix_cache_bytes == DEFAULT_PREFIX_CACHE_BYTES { 0 } else { options.prefix_cache_bytes as u64 };
        // As a prompt of that length takes them, in one pass.
        let tokens = kept.saturating_add(pass).saturating_mul(n_ctx as u64);
        let alone = Self { load: model.rss_bytes(), planned: tokens.saturating_add(cache), kept, pass };
        let Some(draft) = &options.spec_draft else { return Ok(alone) };

        let header = ModelHeader::open(&draft.path).with_context(|| format!("draft model {}", draft.path.display()))?;
        let n_ctx = check_header(&header)?.trained_ctx.min(n_ctx);
        let draft = FitShape::from_header(&header, 1)?;
        let row = draft.kv_cache_bytes();
        Ok(Self {
            load: alone.load.saturating_add(draft.weights),
            planned: alone.planned.saturating_add(row.saturating_mul(n_ctx as u64)),
            kept: alone.kept.saturating_add(row),
            // One of the two runs at a time.
            pass,
        })
    }

    fn whole(self) -> u64 {
        self.load.saturating_add(self.planned)
    }
}

/// How a model with experts is loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    pub(crate) sizes: ExpertSizes,
    pub(crate) place: Place,
    /// For a budget that `auto` chose: what a conversation takes beside it.
    pub(crate) growth: Option<Growth>,
}

/// How the model `header` describes is loaded with `options`; `None` for one without experts.
pub(crate) fn choose(header: &ModelHeader, options: &EngineOptions) -> Result<Option<Choice>> {
    let Some(sizes) = ExpertSizes::of(header)? else { return Ok(None) };
    let (place, growth) = match ExpertMemory::from_env()? {
        ExpertMemory::All => (Place::Memory, None),
        // A stated size stays what it is.
        ExpertMemory::Bytes(size) => (stated(&sizes, size)?, None),
        ExpertMemory::Auto => {
            let takes = Takes::of(header, options)?;
            let place = auto(&sizes, takes, Limits::now())?;
            (place, Some(Growth { planned_bytes: takes.planned, kept_bytes: takes.kept, pass_bytes: takes.pass }))
        }
    };
    Ok(Some(Choice { sizes, place, growth }))
}

fn stated(sizes: &ExpertSizes, asked: u64) -> Result<Place, MemoryRefusal> {
    if asked < sizes.min_budget {
        return Err(MemoryRefusal::TooFew { asked, needs: sizes.min_budget });
    }
    Ok(Place::Disk(asked))
}

/// In memory when all of the model and the planned conversation have room; else on disk, with
/// the memory that everything but the experts leaves, or the least there can be. Refused when
/// not even the load fits with that.
fn auto(sizes: &ExpertSizes, takes: Takes, limits: Limits) -> Result<Place, MemoryRefusal> {
    let room = limits.room();
    if takes.whole() <= room {
        return Ok(Place::Memory);
    }
    let (needs, may_take) = (sizes.least(takes.load), limits.most());
    if needs > may_take {
        return Err(MemoryRefusal::NotEvenPaged { needs, may_take });
    }
    let left = room.saturating_sub(sizes.others(takes.whole()));
    if left < sizes.min_budget {
        eprintln!(
            "bfi: memory is short: the model's experts get the least they run in, {}, and a long conversation may not fit",
            format_bytes(sizes.min_budget)
        );
    }
    Ok(Place::Disk(left.max(sizes.min_budget)))
}

/// Whether a host that holds a model should drop it before it loads the one at `path`, by the
/// rule that load goes by: the new one does not fit whole in what is available beside the held
/// one, and may without it. `held_pages`: the held model reads its experts from disk, and so
/// fills the memory there was. Only then does a model without experts ask for its room.
pub fn needs_the_room(path: &Path, options: &EngineOptions, held_pages: bool) -> bool {
    // The load reads the same files next, and its error is the one that is told.
    asks_for_room(path, options, held_pages).unwrap_or(false)
}

fn asks_for_room(path: &Path, options: &EngineOptions, held_pages: bool) -> Result<bool> {
    let header = ModelHeader::open(path)?;
    let limits = Limits::now();
    let Some(sizes) = ExpertSizes::of(&header)? else {
        return Ok(held_pages && Takes::of(&header, options)?.whole() > limits.room());
    };
    let (setting, takes) = (ExpertMemory::from_env()?, Takes::of(&header, options)?);
    // No model with experts takes an adapter.
    let refused = options.lora_adapter.is_some() || never_loads(setting, &sizes, takes, limits);
    Ok(!refused && wanted(setting, &sizes, takes.whole()) > limits.room())
}

/// Whether the load is refused with all of the machine to itself.
fn never_loads(setting: ExpertMemory, sizes: &ExpertSizes, takes: Takes, limits: Limits) -> bool {
    match setting {
        ExpertMemory::Auto => sizes.least(takes.load) > limits.at_best(),
        ExpertMemory::Bytes(size) => stated(sizes, size).is_err(),
        ExpertMemory::All => false,
    }
}

/// What a model takes when its experts get the memory they are meant to have.
fn wanted(setting: ExpertMemory, sizes: &ExpertSizes, whole: u64) -> u64 {
    match setting {
        ExpertMemory::Auto | ExpertMemory::All => whole,
        ExpertMemory::Bytes(size) => sizes.others(whole).saturating_add(size),
    }
}

#[cfg(test)]
#[path = "choice_tests.rs"]
pub(crate) mod tests;
