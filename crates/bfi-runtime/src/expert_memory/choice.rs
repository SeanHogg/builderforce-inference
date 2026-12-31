//! Whether a model's experts are all in memory or read from disk: the rule for `auto`
//! (`docs/design/moe.md`, "Choosing"), and what of the memory a model takes it counts.
//!
//! A load is refused only for what the load itself takes. What a conversation takes later
//! chooses between memory and disk, and no more than that.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use bfi_core::DType;
use bfi_gguf::ModelHeader;
use bfi_models::{check_header, kv_cache, kv_rows, ExpertSizes, StepMemory};

use super::limits::{Allowed, Limits};
use super::setting::ExpertMemory;
use super::{Growth, CPU_MEMORY_EXCEEDED, PLANNED_CONTEXT};
use crate::engine::{known_for_discrete_gpu, EngineOptions, LoraDir, DEFAULT_PREFIX_CACHE_BYTES};
use crate::fit::{format_bytes, FitShape};

/// Where the experts of a model go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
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
    #[error(
        "the model needs {}, over the {} this host lets a model take: raise that limit, since more free memory does not change it",
        said(.needs),
        said(.cap)
    )]
    OverCap { needs: u64, cap: u64 },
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
    /// What a pass holds, the hidden rows of its tokens included. What it holds whatever its
    /// length is in `load`.
    pass: StepMemory,
}

impl Takes {
    fn of(header: &ModelHeader, options: &EngineOptions) -> Result<Self> {
        Self::of_as(header, options, kv_cache::kv_dtype())
    }

    /// [`Self::of`] with the K/V cache in `kv_dtype`.
    fn of_as(header: &ModelHeader, options: &EngineOptions, kv_dtype: DType) -> Result<Self> {
        let trained = check_header(header)?.trained_ctx;
        let n_ctx = trained.min(PLANNED_CONTEXT);
        let model = FitShape::from_header_as(header, 0, kv_dtype)?;
        let kept = FitShape { n_ctx: 1, ..model }.kv_cache_bytes();
        // The F32 copy of a packed cache grows with the tokens that are kept, not with the pass.
        let rows = |n_ctx| FitShape { n_ctx, step: StepMemory { per_position: 0, ..model.step }, ..model }.activations_bytes();
        let pass = StepMemory { per_token: rows(1).saturating_sub(rows(0)), fixed: 0, ..model.step };
        // The default size is a limit that nobody chose, and an empty cache takes nothing.
        let cache = if options.prefix_cache_bytes == DEFAULT_PREFIX_CACHE_BYTES { 0 } else { options.prefix_cache_bytes as u64 };
        // As a prompt of that length takes them, in one pass, with the K/V rows ahead of it.
        let tokens = kept.saturating_mul(kv_rows(n_ctx, trained) as u64).saturating_add(pass.bytes(n_ctx as u64, n_ctx as u64));
        let alone = Self { load: model.rss_bytes(), planned: tokens.saturating_add(cache), kept, pass };
        let Some(draft) = &options.spec_draft else { return Ok(alone) };

        let header = ModelHeader::open(&draft.path).with_context(|| format!("draft model {}", draft.path.display()))?;
        let trained = check_header(&header)?.trained_ctx;
        let rows = kv_rows(trained.min(n_ctx), trained);
        let draft = FitShape::from_header_as(&header, 1, kv_dtype)?;
        let row = draft.kv_cache_bytes();
        Ok(Self {
            load: alone.load.saturating_add(draft.weights),
            planned: alone.planned.saturating_add(row.saturating_mul(rows as u64)),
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
    /// And what it leaves free for other programs ([`ExpertMemory::keep_free`]).
    pub(crate) keep_free: Option<u64>,
}

/// How the model `header` describes is loaded with `options`; `None` for one without experts.
pub(crate) fn choose(header: &ModelHeader, options: &EngineOptions) -> Result<Option<Choice>> {
    let Some(sizes) = ExpertSizes::of(header)? else { return Ok(None) };
    let (setting, takes) = (ExpertMemory::from_env()?, Takes::of(header, options)?);
    let limits = Limits::now();
    let place = placed(setting, &sizes, takes, limits, None)?;
    // A stated size stays what it is.
    let growth = (setting == ExpertMemory::Auto)
        .then_some(Growth { planned_bytes: takes.planned, kept_bytes: takes.kept, pass: takes.pass });
    Ok(Some(Choice { sizes, place, growth, keep_free: setting.keep_free(limits) }))
}

/// What a host that has a limit of its own counts for a model with experts, all of them in memory.
#[derive(Clone, Copy, Debug)]
pub struct HostPlan {
    /// What the model cannot do without. More than the limit of it refuses the load.
    pub load: u64,
    /// What it should have beside that. It chooses between memory and disk, and refuses nothing.
    pub planned: u64,
    /// The most a model may keep for as long as it is loaded, whatever is free. Under `auto`,
    /// experts that are read from disk may take more: they give it back ([`Limits::paged_room`]).
    pub cap: u64,
    /// The memory there is.
    pub limits: Limits,
}

/// Where the experts of a model go by `setting`, for a host that loads models itself. With a lot
/// of room over the host's limit, `auto` may give more than all of the experts can use.
pub fn place_experts(setting: ExpertMemory, sizes: &ExpertSizes, plan: HostPlan) -> Result<Place, MemoryRefusal> {
    let HostPlan { load, planned, cap, limits } = plan;
    placed(setting, sizes, Takes { load, planned, kept: 0, pass: StepMemory::default() }, limits, Some(cap))
}

/// The one rule every host goes by. `cap` is the host's own limit, if it has one: under it, what
/// the load takes must fit.
fn placed(setting: ExpertMemory, sizes: &ExpertSizes, takes: Takes, limits: Limits, cap: Option<u64>) -> Result<Place, MemoryRefusal> {
    let (asked, needs) = match setting {
        // Paging a small model can take more than all of it does.
        ExpertMemory::Auto => (None, sizes.least(takes.load).min(takes.load)),
        ExpertMemory::All => (Some(Place::Memory), takes.load),
        ExpertMemory::Bytes(size) => (Some(stated(sizes, size)?), wanted(setting, sizes, takes.load)),
    };
    if let Some(cap) = cap.filter(|&cap| needs > cap) {
        return Err(MemoryRefusal::OverCap { needs, cap });
    }
    match asked {
        Some(place) => Ok(place),
        None => auto(sizes, takes, Allowed::under(limits, cap.unwrap_or(u64::MAX))),
    }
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
fn auto(sizes: &ExpertSizes, takes: Takes, allowed: impl Into<Allowed>) -> Result<Place, MemoryRefusal> {
    let Allowed { room, paged_room, most: may_take } = allowed.into();
    if takes.whole() <= room {
        return Ok(Place::Memory);
    }
    let needs = sizes.least(takes.load);
    if needs > may_take {
        return Err(MemoryRefusal::NotEvenPaged { needs, may_take });
    }
    let left = paged_room.saturating_sub(sizes.others(takes.whole()));
    if left < sizes.min_budget {
        eprintln!(
            "bfi: memory is short: the model's experts get the least they run in, {}, and a long conversation may not fit",
            format_bytes(sizes.min_budget)
        );
    }
    Ok(Place::Disk(left.max(sizes.min_budget)))
}

/// The model a host holds while it is asked for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldModel {
    /// It reads its experts from disk, and so fills the memory there was.
    pub pages: bool,
    /// The memory it gives back when it is dropped.
    pub bytes: u64,
}

/// Whether a host that holds a model should drop it before it loads the one at `path`, by the
/// rule that load goes by: the new one does not fit whole in what is available beside the held
/// one, and may without it. A model without experts asks only for the room of one that pages,
/// and not when it is known to go to a GPU with memory of its own.
pub fn needs_the_room(path: &Path, options: &EngineOptions, held: HeldModel) -> bool {
    // The load reads the same files next, and its error is the one that is told.
    asks_for_room(path, options, held).unwrap_or(false)
}

fn asks_for_room(path: &Path, options: &EngineOptions, held: HeldModel) -> Result<bool> {
    let header = ModelHeader::open(path)?;
    let limits = Limits::now();
    let Some(sizes) = ExpertSizes::of(&header)? else {
        if !held.pages {
            return Ok(false);
        }
        let adapter = options.lora_adapter.as_ref().map(LoraDir::load).transpose()?.map(Arc::new);
        // As the load on the CPU counts it.
        let merged = adapter.as_ref().map_or(0, |adapter| adapter.extra_bytes(&header));
        let whole = Takes::of(&header, options)?.whole().saturating_add(merged);
        return Ok(whole > limits.room() && !known_for_discrete_gpu(&header, adapter, options));
    };
    let (setting, takes) = (ExpertMemory::from_env()?, Takes::of(&header, options)?);
    // No model with experts takes an adapter, and none goes to a GPU.
    let refused = options.lora_adapter.is_some() || never_loads(setting, &sizes, takes, limits.without(held.bytes));
    Ok(!refused && wanted(setting, &sizes, takes.whole()) > limits.room())
}

/// Whether the load is refused though it may take `most`.
fn never_loads(setting: ExpertMemory, sizes: &ExpertSizes, takes: Takes, most: u64) -> bool {
    match setting {
        ExpertMemory::Auto => sizes.least(takes.load) > most,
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
