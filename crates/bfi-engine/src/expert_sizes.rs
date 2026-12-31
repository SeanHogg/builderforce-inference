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
/// `contextTokens` and `stepBytes` are those of a CPU load on this host with `opts`, whose
/// mistakes are treated as that load treats them. `architecture` is the family a load goes by,
/// which may be one it refuses.
pub fn expert_sizes(path: &str, opts: &LoadOptions, profile: &HostProfile) -> Result<Option<Value>, EngineError> {
    opts.check()?;
    let failed = |e: anyhow::Error| classify(Kind::LoadFailed, &e).noting(format_args!("modelPath {path}"));
    let file = load_file::open(path)?;
    let header = file.header();
    let Some(sizes) = ExpertSizes::of(header).map_err(failed)? else { return Ok(None) };
    let kv = opts.cpu_kv_dtype();
    let ctx = sequence_shape(header).map_err(failed)?.cpu_served_context(opts.cpu_kv_budget(profile), kv);
    Ok(Some(json!({
        "architecture": header.architecture(),
        "totalBytes": sizes.total_bytes,
        "memoryBytes": sizes.memory_bytes,
        "tokenBytes": sizes.token_bytes,
        "minBudgetBytes": sizes.min_budget,
        "stepBytes": step_bytes(header, opts, kv, ctx)?,
        "contextTokens": ctx,
    })))
}
