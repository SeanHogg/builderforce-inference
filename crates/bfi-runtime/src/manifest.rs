//! `ArtifactManifest` sidecars (own-model spec §2): the `manifest.json` BuilderForce writes
//! beside a tenant artifact in the model store (`<store>/tenant/<artifactId>/`). The
//! registry lives in BuilderForce; bfi only READS the manifest to name, serve and describe
//! what is on disk. Field names match `@builderforce/model-artifact` (`manifest.ts`)
//! exactly, so one JSON file is read by both.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::digest::DigestAlg;

mod adapter;
mod numbers;
mod path;
pub(crate) mod tally;
mod validate;

pub use adapter::AdapterFiles;
pub use numbers::MAX_SAFE_INTEGER;
pub(crate) use path::{safe_path, ArtifactDir};
pub use path::{is_blank, MAX_ARTIFACT_PATH_LENGTH};

/// The sidecar's file name in an artifact directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The longest manifest read: tens of thousands of listed files, and never a model file put
/// in its place (a scan would read it into memory at every listing).
const MAX_MANIFEST_BYTES: u64 = 16 << 20;
/// The store subdirectory tenant artifacts live under, and the prefix of their model names.
pub const TENANT_DIR: &str = "tenant";

/// The largest `files[].bytes` a stored manifest may carry: JS `Number.MAX_SAFE_INTEGER`
/// (2^53 - 1), matching the TypeScript host's `Number.isSafeInteger` size check, so a size
/// one reader accepts the other never refuses.
pub const MAX_SAFE_BYTES: u64 = MAX_SAFE_INTEGER;

/// `ArtifactFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArtifactFormat {
    Evermind,
    Gguf,
    Onnx,
    Safetensors,
    LoraAdapter,
    HfBundle,
}

impl ArtifactFormat {
    /// The id as the contract spells it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Evermind => "evermind",
            Self::Gguf => "gguf",
            Self::Onnx => "onnx",
            Self::Safetensors => "safetensors",
            Self::LoraAdapter => "lora-adapter",
            Self::HfBundle => "hf-bundle",
        }
    }

    /// `ARTIFACT_FORMATS[format].runsOn` includes `bfi`: a GGUF, or an adapter over one.
    pub fn served_by_bfi(self) -> bool {
        matches!(self, Self::Gguf | Self::LoraAdapter)
    }
}

/// `ArtifactBase`: a registered artifact, or a pinned Hugging Face repo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactBase {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_repo: Option<String>,
    pub revision: String,
    pub fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactFile {
    pub path: String,
    /// Lowercase hex, computed by [`ArtifactFile::alg`].
    pub sha256: String,
    /// A whole number; an integral float token (`6.0`) reads as one, as `JSON.parse` does.
    #[serde(deserialize_with = "numbers::whole_u64")]
    pub bytes: u64,
    /// How `sha256` was computed. Absent reads as `sha256` ([`ArtifactFile::alg`]); a value
    /// bfi does not know is kept as [`DigestAlg::Unknown`]: the manifest still lists and
    /// serves, and only `bfi verify` fails the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest_alg: Option<DigestAlg>,
}

impl ArtifactFile {
    /// The algorithm `sha256` was computed with (`fileDigestAlg`: absent = `sha256`).
    pub fn alg(&self) -> DigestAlg {
        self.digest_alg.clone().unwrap_or_default()
    }

    /// Whether the file is a GGUF: its extension is `gguf`, in any case.
    pub fn is_gguf(&self) -> bool {
        Path::new(&self.path).extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_digest: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rouge_l: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perplexity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<f64>,
}

/// `EvalSummary`. `scored: false` means nothing could score the artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalSummary {
    pub suite: String,
    /// A whole number; an integral float token reads as one (`numbers::whole_u64`).
    #[serde(deserialize_with = "numbers::whole_u64")]
    pub rows: u64,
    pub metrics: EvalMetrics,
    pub scored: bool,
    pub engine: String,
    pub artifact_digest: String,
}

/// `ArtifactManifest`: one immutable artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactManifest {
    pub id: String,
    /// A whole number; an integral float token reads as one (`numbers::whole_i64`).
    #[serde(deserialize_with = "numbers::whole_i64")]
    pub tenant_id: i64,
    pub format: ArtifactFormat,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<ArtifactBase>,
    /// The artifact this adapter applies over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_of: Option<String>,
    #[serde(default)]
    pub files: Vec<ArtifactFile>,
    pub license: String,
    #[serde(default)]
    pub provenance: ArtifactProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<EvalSummary>,
    /// The Own Model journey trace (§4a, 32 hex) the artifact was built on: a serve span of
    /// this artifact (`bfi run --metrics-json`) carries it, so it joins the same journey.
    /// Absent on a manifest written before the field existed.
    #[serde(rename = "traceId", default, skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
}

impl ArtifactManifest {
    /// Parse a `manifest.json`: a JSON object of the manifest's shape (`validate::shape`:
    /// never a positional array, nor a metric that is not a number); a file path outside the
    /// artifact directory refuses it ([`ArtifactFile::relative_path`]).
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let value: Value = serde_json::from_slice(bytes).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        validate::shape(&value).map_err(|why| format!("{MANIFEST_FILE}: {why}"))?;
        let m: Self = serde_json::from_value(value).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        for f in &m.files {
            f.relative_path()?;
        }
        Ok(m)
    }

    /// Parse the `manifest.json` of the store folder `<store>/tenant/<folder>/`, held to what
    /// BuilderForce's `tenantManifestProblem` accepts (the shared golden fixture is the
    /// spec): [`Self::from_json`], then `validate::stored` (the folder, the files, the
    /// number ranges, the base and adapter refs, the trace). An unknown `digestAlg` is
    /// accepted. What the store scan and `bfi verify` read; [`Self::from_json`] stays the
    /// plain parse.
    pub fn from_json_in(folder: &str, bytes: &[u8]) -> Result<Self, String> {
        let m = Self::from_json(bytes)?;
        validate::stored(folder, &m).map_err(|why| format!("{MANIFEST_FILE}: {why}"))?;
        Ok(m)
    }

    /// The manifest of the artifact folder `dir` ([`Self::from_json_in`]), read whole up to
    /// [`MAX_MANIFEST_BYTES`]: what the store scan and `bfi verify` both read.
    pub fn read_in(dir: &Path) -> Result<Self, String> {
        // A folder whose name is not UTF-8 names no artifact id: refused, never read as "".
        let folder = dir.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("folder name {:?} is not UTF-8", dir.file_name()))?;
        let mut bytes = Vec::new();
        tally::fs_call();
        std::fs::File::open(dir.join(MANIFEST_FILE))
            .and_then(|f| f.take(MAX_MANIFEST_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(format!("{MANIFEST_FILE}: is over {MAX_MANIFEST_BYTES} bytes"));
        }
        Self::from_json_in(folder, &bytes)
    }

    /// The store name a tenant artifact is served under: `tenant/<artifactId>`.
    pub fn model_name(&self) -> String {
        tenant_model_name(&self.id)
    }

    /// The artifact an adapter applies over: `adapterOf`, else the base's `artifactId`.
    pub fn base_artifact(&self) -> Option<&str> {
        self.adapter_of
            .as_deref()
            .or_else(|| self.base.as_ref().and_then(|b| b.artifact_id.as_deref()))
    }
}

/// The ONE spelling of a tenant artifact's store name, `tenant/<artifactId>`: the model it
/// is served as, and the base ref an `adapter_base_missing` refusal names (bfi never
/// learns a host's catalog refs; the host maps this one).
pub fn tenant_model_name(artifact_id: &str) -> String {
    format!("{TENANT_DIR}/{artifact_id}")
}

/// Whether one path segment (a folder name, or the first segment of a model name) names
/// the tenant folder: [`TENANT_DIR`] in any ASCII case, ignoring trailing `.` and spaces
/// (which Windows drops from a file name, so `tenant.` and `tenant ` open `tenant` there).
/// The ONE rule the store walk, the tenant-artifact check and the server's request names
/// share. Where a filesystem tells `Tenant` (or `tenant.`) from `tenant`, the walk also
/// checks the folder IS `<store>/tenant` before skipping it.
pub fn is_tenant_dir_name(segment: &str) -> bool {
    segment.trim_end_matches(['.', ' ']).eq_ignore_ascii_case(TENANT_DIR)
}

/// Whether the canonical path `real` lies under the store's tenant folder: its first
/// component below the canonical store root `root` passes [`is_tenant_dir_name`] (any case,
/// trailing `.`/space ignored). The ONE "is this under tenant" rule for what a path resolves
/// to, shared by the store walk (a `.gguf` link) and a server request name
/// ([`crate::StoreScan::resolve_in_store`]), so the two never disagree on a filesystem that
/// tells `Tenant` from `tenant`. A path not under `root` is not.
pub fn under_store_tenant(real: &Path, root: &Path) -> bool {
    real.strip_prefix(root)
        .ok()
        .and_then(|rest| rest.components().next())
        .and_then(|first| first.as_os_str().to_str())
        .is_some_and(is_tenant_dir_name)
}

/// The artifact id of a tenant model name (`tenant/<artifactId>` → `<artifactId>`), the
/// inverse of [`tenant_model_name`]; `None` for a name not under `tenant/`. The rest is
/// returned as written (possibly empty, or not a safe id): the caller decides what it names.
pub fn tenant_artifact_id(name: &str) -> Option<&str> {
    name.strip_prefix(TENANT_DIR)?.strip_prefix('/')
}

/// An artifact id a folder may be named by: `^[A-Za-z0-9_-]+$` (BuilderForce's
/// `isSafeArtifactId`), so the id is one path segment on every platform.
pub fn is_safe_artifact_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// A Hugging Face repo a manifest's `base.hfRepo` may name:
/// `^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$` (one `org/name`, each part
/// starting alphanumeric, so it is never `.`, `..` or a path).
pub fn is_hf_repo(repo: &str) -> bool {
    let part = |s: &str| {
        let mut bytes = s.bytes();
        bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
            && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    repo.split_once('/').is_some_and(|(org, name)| part(org) && part(name))
}

/// Whether `value` is a sha256 hex digest as a manifest writes it: 64 lowercase hex.
pub fn is_sha256_hex(value: &str) -> bool {
    is_lower_hex(value, 64)
}

/// Exactly `len` lowercase hex characters.
fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A W3C trace id: 32 lowercase hex characters (`isTraceId`), the only `traceId` a
/// manifest may carry.
pub fn is_trace_id(value: &str) -> bool {
    is_lower_hex(value, 32)
}

/// What `/v1/models` and `bfi ls` show of a tenant model.
#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    pub manifest: ArtifactManifest,
    /// The artifact's own directory in the store (`<store>/tenant/<artifactId>/`): what
    /// `bfi rm` removes, whatever subfolder its files sit in.
    pub dir: PathBuf,
}

impl Provenance {
    /// The provenance block: artifact id, format, architecture, base, adapterOf, license,
    /// the job / dataset it came from, and the eval summary (when it was scored).
    pub fn to_json(&self) -> Value {
        let m = &self.manifest;
        let mut v = json!({
            "artifactId": m.id,
            "tenantId": m.tenant_id,
            "format": m.format.id(),
            "architecture": m.architecture,
            "license": m.license,
            "provenance": m.provenance,
        });
        if let Some(base) = &m.base {
            v["base"] = json!(base);
        }
        if let Some(of) = &m.adapter_of {
            v["adapterOf"] = json!(of);
        }
        if let Some(metrics) = &m.metrics {
            v["metrics"] = json!(metrics);
        }
        if let Some(trace) = &m.trace_id {
            v["traceId"] = json!(trace);
        }
        v
    }

    /// One line for `bfi ls`: format, base, and the eval scores when there are any.
    pub fn summary(&self) -> String {
        let m = &self.manifest;
        let mut parts = vec![m.format.id().to_string(), m.architecture.clone()];
        if let Some(base) = m.base_artifact().map(str::to_string).or_else(|| m.base.as_ref().and_then(|b| b.hf_repo.clone())) {
            parts.push(format!("over {base}"));
        }
        parts.push(m.license.clone());
        if let Some(e) = m.metrics.as_ref().filter(|e| e.scored) {
            let scores: Vec<String> = [("exact", e.metrics.exact), ("rougeL", e.metrics.rouge_l), ("ppl", e.metrics.perplexity), ("judge", e.metrics.judge)]
                .iter()
                .filter_map(|(k, v)| v.map(|v| format!("{k}={v:.3}")))
                .collect();
            if !scores.is_empty() {
                parts.push(scores.join(" "));
            }
        }
        parts.join(" · ")
    }
}

#[cfg(test)]
pub(crate) mod tests;
