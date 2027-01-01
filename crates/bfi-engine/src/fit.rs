//! `BfiEngine.fit(path, options)`: what a CPU `load` of the model file at `path` takes on this
//! host, from the file's header alone — so a host decides whether to download a model, or route
//! to it, by the load's own plan instead of an estimate of its own. Of a model in several parts,
//! `path` is the first one's, as with [`crate::expert_sizes`].
//!
//! Every figure is the one `load` plans with (`CpuSink::start`): the weights as they are held
//! (`bfi_models::weight_memory`), the F32 growth of a merged LoRA adapter's targets
//! (`LoraAdapter::extra_bytes`) and the adapter itself while it merges (`LoraAdapter::held_bytes`),
//! the K/V cache and recurrent state of the served context
//! (`SequenceShape::cpu_served_context` / `cpu_memory_bytes`), the working set and, for a model
//! with experts or only recurrent layers, what a step holds beside it
//! ([`crate::load_host::step_bytes`]), the draft a load expects (`Room`), and where the experts
//! go (`bfi_runtime::place_experts` over the same setting and room, on the host's budget as a
//! FIXED machine — the report outlives the moment's free memory, so none of it decides).
//! Nothing is computed twice: a host that has this report needs no rule of its own for any of it.
//!
//! The report is the CPU backend's plan: `device` says so. It says NOTHING of a GPU allocation —
//! whether the same file fits a graphics device's buffers is a question this header read does
//! not answer. What could not be derived exactly (an adapter declared without its folder) is
//! named in `unknowns`, never silently estimated. A header the load refuses
//! (`bfi_models::check_header`) is refused here too, and so is an unreadable file: a host then
//! keeps its own fallback, knowing it has no exact report.

use std::path::Path;

use bfi_models::kv_plan::{kv_bytes_per_token_as, CPU_WORKING_SET_BYTES};
use bfi_models::{check_header, sequence_shape, weight_memory, ExpertSizes, LoraAdapter};
use bfi_runtime::{place_experts, ExpertMemory, HostPlan, Limits, Place};
use serde_json::{json, Value};

use crate::errors::{classify, error, EngineError, Kind};
use crate::experts::{self, Room};
use crate::host::HostProfile;
use crate::load_file;
use crate::load_host::step_bytes;
use crate::load_options::LoadOptions;

/// The adapter of a `loraAdapter` option: read from its `dir` (checked against the base, as a
/// load checks the one it is streamed), or only declared for a stream — then its file bytes are
/// counted and its F32 merge growth is an `unknowns` entry, not an estimate.
struct AdapterRead {
    adapter: Option<LoraAdapter>,
    file_bytes: u64,
}

impl AdapterRead {
    fn of(opts: &LoadOptions, header: &bfi_gguf::ModelHeader, unknowns: &mut Vec<String>) -> Result<Option<Self>, EngineError> {
        let Some(spec) = &opts.lora_adapter else { return Ok(None) };
        let refused = |e: bfi_models::LoraError| error(Kind::AdapterRefused, e);
        match &spec.dir {
            Some(dir) => {
                let read = LoraAdapter::from_dir(Path::new(dir)).map_err(refused)?;
                let read = match &spec.architecture {
                    Some(arch) => read.with_architecture(arch.clone()),
                    None => read,
                };
                read.check_base(header).map_err(refused)?;
                let file_bytes = std::fs::metadata(Path::new(dir).join(bfi_models::lora::ADAPTER_WEIGHTS_FILE))
                    .map(|m| m.len())
                    .unwrap_or(spec.total_bytes as u64);
                Ok(Some(Self { adapter: Some(read), file_bytes }))
            }
            None => {
                unknowns.push("loraMergeBytes: the adapter's files were not read (no loraAdapter.dir), its F32 merge growth is not counted".into());
                Ok(Some(Self { adapter: None, file_bytes: spec.total_bytes as u64 }))
            }
        }
    }

    /// Extra host bytes the merged targets take over the base's packed tensors.
    fn merge_bytes(&self, header: &bfi_gguf::ModelHeader) -> u64 {
        self.adapter.as_ref().map_or(0, |a| a.extra_bytes(header))
    }

    /// The adapter itself, held while it merges (the merge peak counts it): the parsed tensors
    /// where they were read, else the file's bytes — what the load holds of it either way.
    fn held_bytes(&self) -> u64 {
        self.adapter.as_ref().map_or(self.file_bytes, |a| a.held_bytes())
    }
}

/// The fit report of the model file at `path` (`BfiFitReport`), for a CPU load on this host with
/// `opts`, whose mistakes are treated as that load treats them.
pub fn fit(path: &str, opts: &LoadOptions, profile: &HostProfile) -> Result<Value, EngineError> {
    opts.check()?;
    let failed = |e: anyhow::Error| classify(Kind::LoadFailed, &e).noting(format_args!("modelPath {path}"));
    let file = load_file::open(path)?;
    let header = file.header();
    // The load's own parse: a header it refuses gets no report.
    check_header(header).map_err(failed)?;
    let kv = opts.cpu_kv_dtype();
    let budget = opts.cpu_kv_budget(profile);
    let shape = sequence_shape(header).map_err(failed)?;
    let planned = shape.cpu_served_context(budget, kv);

    let mut unknowns = Vec::new();
    let adapter = AdapterRead::of(opts, header, &mut unknowns)?;
    let merged = adapter.as_ref().map_or(0, |a| a.merge_bytes(header));
    let adapter_held = adapter.as_ref().map_or(0, AdapterRead::held_bytes);
    let weights_base = weight_memory(header).map_err(failed)?;
    let weights = weights_base.saturating_add(merged);
    let sizes = ExpertSizes::of(header).map_err(failed)?;
    let mut need = shape.cpu_memory_bytes(weights, planned, kv).saturating_add(adapter_held);
    let mut step = 0;
    if sizes.is_some() || shape.kv.n_layer == 0 {
        step = step_bytes(header, opts, kv, planned)?;
        need = need.saturating_add(step);
    }
    let cap = profile.cpu_memory_cap;
    let room = Room::new(opts, need, weights, cap);
    let draft = room.draft();

    // A context of 0 is the load's own refusal: the recurrent state alone is over the K/V budget.
    let mut detail = (planned == 0).then(|| format!("{} bytes of recurrent state exceed kvBudgetBytes ({budget})", shape.recurrent_bytes));

    // Where the experts go, by the rule and the machine the load goes by — the machine FIXED to
    // the host's own budget: a report is cached by the file and the options, so it cannot carry
    // a snapshot of what was free this moment, and `paged_room` over it never exceeds `cap`.
    let mut held = need;
    let mut placement = None;
    if let Some(sizes) = &sizes {
        let setting = experts::setting(opts)?;
        let plan = HostPlan { load: need, planned: room.planned_beside(), cap, limits: fixed_limits(cap) };
        match place_experts(setting, sizes, plan) {
            Ok(Place::Memory) => placement = Some(("memory", None)),
            Ok(Place::Disk(bytes)) => {
                // What all of the experts could not use stays free. A stated size stays what it is.
                let paged = if setting == ExpertMemory::Auto { bytes.min(sizes.max_budget()) } else { bytes };
                held = sizes.others(need).saturating_add(paged);
                placement = Some(("disk", Some(paged)));
            }
            Err(why) => {
                held = sizes.least(need);
                detail = Some(experts::refused(why).to_string());
                placement = Some(("refused", None));
            }
        }
    }

    let need_total = held.saturating_add(draft);
    // A model whose experts are read from disk may hold more than the cap: the paged share is
    // given back under pressure, and the load admits it. Anything else must fit the cap.
    let paged = matches!(placement, Some(("disk", _)));
    let fits = detail.is_none() && (paged || need_total <= cap);
    if detail.is_none() && !fits {
        detail = Some(format!("{need_total} bytes of weights, K/V and working set are over this host's {cap} for the CPU backend"));
    }

    let mut breakdown = json!({
        "weightsBytes": weights_base,
        "kvCacheBytes": kv_bytes_per_token_as(&shape.kv, kv).saturating_mul(planned as u64),
        "recurrentStateBytes": shape.recurrent_bytes,
        "workingSetBytes": CPU_WORKING_SET_BYTES,
        "stepBytes": step,
    });
    if let Some(read) = &adapter {
        breakdown["loraAdapterBytes"] = json!(read.file_bytes);
        breakdown["loraMergeBytes"] = json!(merged);
    }
    if opts.draft_model.is_some() {
        breakdown["draftBytes"] = json!(draft);
    }

    let mut report = json!({
        "device": "cpu",
        "architecture": header.architecture(),
        "kvDtype": kv_name(kv),
        "fits": fits,
        "needBytes": need_total,
        "budgetBytes": cap,
        "contextTokens": planned,
        "breakdown": breakdown,
        "unknowns": unknowns,
    });
    if let (Some(sizes), Some((where_, paged))) = (&sizes, placement) {
        let mut placed = json!({
            "totalBytes": sizes.total_bytes,
            "memoryBytes": sizes.memory_bytes,
            "tokenBytes": sizes.token_bytes,
            "minBudgetBytes": sizes.min_budget,
            "placement": where_,
        });
        if let Some(budget) = paged {
            placed["budgetBytes"] = json!(budget);
        }
        report["experts"] = placed;
    }
    if let Some(why) = detail {
        report["detail"] = json!(why);
    }
    Ok(report)
}

/// The machine a report plans for: the host's own `cap`, asked of nobody. A report is cached by
/// the file and the options, so what is free this moment (`Limits::now`) must not decide the
/// experts' placement — a busy machine's snapshot would misjudge every later read of the cache.
/// With `exact: false`, `Limits::paged_room` is capped: the experts' budget never exceeds `cap`.
fn fixed_limits(cap: u64) -> Limits {
    Limits { total: u64::MAX, budget: cap, available: Some(u64::MAX), exact: false }
}

/// The K/V cache type as the load options spell it.
fn kv_name(kv: bfi_core::DType) -> &'static str {
    match kv {
        bfi_core::DType::F16 => "f16",
        bfi_core::DType::Q8_0 => "q8_0",
        _ => "f32",
    }
}

#[cfg(test)]
#[path = "fit_tests.rs"]
mod tests;
