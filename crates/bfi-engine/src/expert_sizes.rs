//! What the experts of a model file take, before any load: for a host that says whether the model
//! fits. The figures are the ones [`crate::load_host`] places the experts by.

use bfi_models::{sequence_shape, ExpertSizes};
use serde_json::{json, Value};

use crate::errors::{classify, EngineError, Kind};
use crate::host::HostProfile;
use crate::load_file;
use crate::load_host::step_bytes;
use crate::load_options::LoadOptions;

/// The sizes of the experts of the model at `path` (`BfiExpertSizes`), from its header alone; of a
/// model in several parts, `path` is the first one's. `None` for a model without experts.
/// `stepBytes` is that of a CPU load on this host without options. `architecture` is the family a
/// load goes by, which may be one it refuses.
pub fn expert_sizes(path: &str, profile: &HostProfile) -> Result<Option<Value>, EngineError> {
    let failed = |e: anyhow::Error| classify(Kind::LoadFailed, &e).noting(format_args!("modelPath {path}"));
    let file = load_file::open(path)?;
    let header = file.header();
    let Some(sizes) = ExpertSizes::of(header).map_err(failed)? else { return Ok(None) };
    let opts = LoadOptions::default();
    let kv = opts.cpu_kv_dtype();
    let ctx = sequence_shape(header).map_err(failed)?.cpu_served_context(profile.cpu_kv_budget_bytes, kv);
    Ok(Some(json!({
        "architecture": header.architecture(),
        "totalBytes": sizes.total_bytes,
        "memoryBytes": sizes.memory_bytes,
        "tokenBytes": sizes.token_bytes,
        "minBudgetBytes": sizes.min_budget,
        "stepBytes": step_bytes(header, &opts, kv, ctx)?,
    })))
}
