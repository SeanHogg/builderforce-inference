//! What a `manifest.json` must be beyond what serde's derive reads, so bfi accepts exactly
//! what BuilderForce's `tenantManifestProblem` accepts (the shared golden fixture is the
//! spec): [`shape`] runs on the raw JSON before serde (serde also reads a struct from a
//! positional array, and ignores an unknown metric key whatever its value), and [`stored`]
//! on the parsed manifest of a store folder.

use serde_json::Value;

use super::numbers::{is_safe_integer, MAX_SAFE_INTEGER};
use super::path::colliding_paths;
use super::{is_hf_repo, is_safe_artifact_id, is_sha256_hex, is_trace_id, ArtifactManifest, MAX_SAFE_BYTES};

/// The fields whose value, when present and not null, must be a JSON object (a null one is
/// left to serde, which refuses or reads it as absent exactly as the TypeScript does).
const OBJECT_FIELDS: &[&str] = &["provenance", "base", "metrics"];

/// The raw manifest's shape: a top-level object; `provenance`, `base` and `metrics` objects;
/// every `files` entry an object; and every value under `metrics.metrics` a number (null
/// reads as absent), so an unknown key is accepted only when it is numeric.
pub(super) fn shape(v: &Value) -> Result<(), String> {
    let m = v.as_object().ok_or("is not a JSON object")?;
    for key in OBJECT_FIELDS {
        if m.get(*key).is_some_and(|f| !f.is_null() && !f.is_object()) {
            return Err(format!("{key} is not an object"));
        }
    }
    if m.get("files").and_then(Value::as_array).is_some_and(|files| files.iter().any(|f| !f.is_object())) {
        return Err("lists a file that is not an object".into());
    }
    if let Some(scores) = m.get("metrics").and_then(|e| e.get("metrics")) {
        let scores = scores.as_object().ok_or("metrics.metrics is not an object")?;
        if let Some((key, _)) = scores.iter().find(|(_, s)| !s.is_number() && !s.is_null()) {
            return Err(format!("metrics.metrics.{key} is not a number"));
        }
    }
    Ok(())
}

/// The parsed manifest of the store folder `folder`: the folder is a safe artifact id the
/// manifest names; it lists at least one file, each no larger than JS's safe integer and
/// with a 64-hex `sha256`, no two of them one file on some platform; `tenantId` and
/// `metrics.rows` are JS-safe integers; `adapterOf` and `base.artifactId` are safe artifact ids
/// and `base.hfRepo` an `org/name` repo; and any `traceId` is 32 hex.
pub(super) fn stored(folder: &str, m: &ArtifactManifest) -> Result<(), String> {
    if !is_safe_artifact_id(folder) {
        return Err(format!("folder {folder:?} is not an artifact id ([A-Za-z0-9_-]+)"));
    }
    if m.id != folder {
        return Err(format!("names artifact {}, not this folder ({folder})", m.id));
    }
    if !is_safe_integer(m.tenant_id) {
        return Err(format!("tenantId {} is outside ±{MAX_SAFE_INTEGER}", m.tenant_id));
    }
    if let Some(rows) = m.metrics.as_ref().map(|e| e.rows).filter(|r| *r > MAX_SAFE_INTEGER) {
        return Err(format!("metrics rows {rows} is above {MAX_SAFE_INTEGER}"));
    }
    if m.files.is_empty() {
        return Err("lists no files".into());
    }
    if let Some(f) = m.files.iter().find(|f| f.bytes > MAX_SAFE_BYTES) {
        return Err(format!("file {:?} size {} is above {MAX_SAFE_BYTES}", f.path, f.bytes));
    }
    if let Some(f) = m.files.iter().find(|f| !is_sha256_hex(&f.sha256)) {
        return Err(format!("file {:?} sha256 {:?} is not 64 lowercase hex", f.path, f.sha256));
    }
    // The second would overwrite the first, which then fails its own digest, or need a folder
    // where the other is a file.
    if let Some((first, second)) = colliding_paths(&m.files) {
        return Err(format!("duplicate file: {first:?} and {second:?} are one file on some platforms"));
    }
    let base_id = m.base.as_ref().and_then(|b| b.artifact_id.as_deref());
    for (field, id) in [("adapterOf", m.adapter_of.as_deref()), ("base.artifactId", base_id)] {
        if let Some(id) = id.filter(|id| !is_safe_artifact_id(id)) {
            return Err(format!("{field} {id:?} is not an artifact id ([A-Za-z0-9_-]+)"));
        }
    }
    if let Some(repo) = m.base.as_ref().and_then(|b| b.hf_repo.as_deref()).filter(|r| !is_hf_repo(r)) {
        return Err(format!("base.hfRepo {repo:?} is not an org/name Hugging Face repo"));
    }
    if let Some(trace) = m.trace_id.as_deref().filter(|t| !is_trace_id(t)) {
        return Err(format!("traceId {trace:?} is not a 32-hex trace id"));
    }
    Ok(())
}
