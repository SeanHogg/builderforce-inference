//! `ArtifactManifest` sidecars (own-model spec §2): the `manifest.json` BuilderForce writes
//! beside a tenant artifact in the model store (`<store>/tenant/<artifactId>/`). The
//! registry lives in BuilderForce; bfi only READS the manifest to name, serve and describe
//! what is on disk. Field names match `@builderforce/model-artifact` (`manifest.ts`)
//! exactly, so one JSON file is read by both.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::digest::DigestAlg;

/// The sidecar's file name in an artifact directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The store subdirectory tenant artifacts live under, and the prefix of their model names.
pub const TENANT_DIR: &str = "tenant";

/// The largest `files[].bytes` a stored manifest may carry: JS `Number.MAX_SAFE_INTEGER`
/// (2^53 - 1), matching the TypeScript host's `Number.isSafeInteger` size check, so a size
/// one reader accepts the other never refuses.
pub const MAX_SAFE_BYTES: u64 = 9_007_199_254_740_991;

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

    /// `path` as a path INSIDE the artifact directory, held to BuilderForce's
    /// `isSafeArtifactPath`: `/`-separated segments, none `..`, `.`, empty or blank, with no
    /// root, drive or stream (`:`) and no `\` (so a manifest escapes on no platform, and one
    /// path names one file everywhere). Anything else is a refusal reason.
    pub fn relative_path(&self) -> Result<PathBuf, String> {
        let path = self.path.as_str();
        let refuse = |why: &str| Err(format!("{MANIFEST_FILE}: file path {path:?} {why}"));
        if is_blank(path) {
            return refuse("is empty");
        }
        if path.chars().any(is_control) {
            return refuse("has a control character (U+0000-U+001F or U+007F)");
        }
        if path.starts_with('/') || path.contains(':') {
            return refuse("is absolute (a root, drive or stream)");
        }
        let segments: Vec<&str> = path.split('/').collect();
        if segments.contains(&"..") {
            return refuse("leaves the artifact directory");
        }
        if path.contains('\\') {
            return refuse("has a backslash (paths are /-separated)");
        }
        if segments.iter().any(|s| is_blank(s) || *s == ".") {
            return refuse("has an empty, blank or `.` segment");
        }
        let relative: PathBuf = segments.iter().collect();
        if !relative.components().all(|c| matches!(c, Component::Normal(_))) {
            return refuse("is not a file inside the artifact directory");
        }
        Ok(relative)
    }

    /// This file's path inside the artifact directory `dir` ([`Self::relative_path`]),
    /// refused when the file on disk resolves (through a symlink) outside `dir`'s canonical
    /// path. A file not on disk is its joined path: the caller reports it missing.
    pub fn path_in(&self, dir: &Path) -> Result<PathBuf, String> {
        let path = dir.join(self.relative_path()?);
        let Ok(real) = path.canonicalize() else { return Ok(path) };
        let root = dir.canonicalize().map_err(|e| format!("{MANIFEST_FILE}: artifact directory {}: {e}", dir.display()))?;
        if !real.starts_with(&root) {
            return Err(format!("{MANIFEST_FILE}: file path {:?} resolves outside the artifact directory", self.path));
        }
        Ok(path)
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
    /// Parse a `manifest.json`; a file path outside the artifact directory refuses it
    /// ([`ArtifactFile::relative_path`]).
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let m: Self = serde_json::from_slice(bytes).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        for f in &m.files {
            f.relative_path()?;
        }
        Ok(m)
    }

    /// Parse the `manifest.json` of the store folder `<store>/tenant/<folder>/`, held to what
    /// BuilderForce's `tenantManifestProblem` accepts (the shared golden fixture is the
    /// spec): [`Self::from_json`], the folder is a safe artifact id the manifest names, it
    /// lists at least one file, each no larger than JS's safe integer and with a 64-hex
    /// `sha256`, and it carries no malformed `traceId`. An unknown `digestAlg` is accepted.
    /// What the store scan and `bfi verify` read; [`Self::from_json`] stays the plain parse.
    pub fn from_json_in(folder: &str, bytes: &[u8]) -> Result<Self, String> {
        let m = Self::from_json(bytes)?;
        if !is_safe_artifact_id(folder) {
            return Err(format!("{MANIFEST_FILE}: folder {folder:?} is not an artifact id ([A-Za-z0-9_-]+)"));
        }
        if m.id != folder {
            return Err(format!("{MANIFEST_FILE}: names artifact {}, not this folder ({folder})", m.id));
        }
        if m.files.is_empty() {
            return Err(format!("{MANIFEST_FILE}: lists no files"));
        }
        if let Some(f) = m.files.iter().find(|f| f.bytes > MAX_SAFE_BYTES) {
            return Err(format!("{MANIFEST_FILE}: file {:?} size {} is above {MAX_SAFE_BYTES}", f.path, f.bytes));
        }
        if let Some(f) = m.files.iter().find(|f| !is_sha256_hex(&f.sha256)) {
            return Err(format!("{MANIFEST_FILE}: file {:?} sha256 {:?} is not 64 lowercase hex", f.path, f.sha256));
        }
        if let Some(trace) = m.trace_id.as_deref().filter(|t| !is_trace_id(t)) {
            return Err(format!("{MANIFEST_FILE}: traceId {trace:?} is not a 32-hex trace id"));
        }
        Ok(m)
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

/// Whether a path (or one of its segments) is blank: empty, or every char whitespace, where
/// whitespace is Rust's `char::is_whitespace` or U+FEFF. That is the union of what JS `\s`
/// and Rust call whitespace, the rule the shared golden fixture states for both readers.
pub fn is_blank(s: &str) -> bool {
    s.chars().all(|c| c.is_whitespace() || c == '\u{FEFF}')
}

/// A C0 control character or DEL (U+0000-U+001F, U+007F): never in an artifact path.
fn is_control(c: char) -> bool {
    matches!(c, '\u{0}'..='\u{1F}' | '\u{7F}')
}

/// The ONE spelling of a tenant artifact's store name, `tenant/<artifactId>`: the model it
/// is served as, and the base ref an `adapter_base_missing` refusal names (bfi never
/// learns a host's catalog refs; the host maps this one).
pub fn tenant_model_name(artifact_id: &str) -> String {
    format!("{TENANT_DIR}/{artifact_id}")
}

/// An artifact id a folder may be named by: `^[A-Za-z0-9_-]+$` (BuilderForce's
/// `isSafeArtifactId`), so the id is one path segment on every platform.
pub fn is_safe_artifact_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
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
pub(crate) mod tests {
    use super::*;

    /// A tenant LoRA adapter's manifest, as BuilderForce writes it.
    pub(crate) fn adapter_manifest() -> Value {
        json!({
            "id": "art_lora1",
            "tenantId": 42,
            "format": "lora-adapter",
            "architecture": "qwen3",
            "base": { "hfRepo": "Qwen/Qwen3-0.6B", "revision": "main", "fingerprint": "sha256:ab" },
            "adapterOf": "art_base1",
            "files": [
                { "path": "adapter_config.json", "sha256": "1".repeat(64), "bytes": 300 },
                { "path": "adapter_model.safetensors", "sha256": "2".repeat(64), "bytes": 4096 }
            ],
            "license": "apache-2.0",
            "provenance": { "jobId": "job_9", "datasetDigest": "sha256:cd" },
            "metrics": {
                "suite": "held-out", "rows": 120, "metrics": { "exact": 0.5, "rougeL": 0.75 },
                "scored": true, "engine": "bfi", "artifactDigest": "sha256:ef"
            }
        })
    }

    #[test]
    fn regression_the_manifest_reads_the_typescript_field_names() {
        let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
        assert_eq!(m.format, ArtifactFormat::LoraAdapter);
        assert_eq!(m.tenant_id, 42);
        assert_eq!(m.base.as_ref().unwrap().hf_repo.as_deref(), Some("Qwen/Qwen3-0.6B"));
        assert_eq!(m.provenance.job_id.as_deref(), Some("job_9"));
        assert_eq!(m.metrics.as_ref().unwrap().metrics.rouge_l, Some(0.75));
        assert_eq!(m.base_artifact(), Some("art_base1"), "adapterOf wins");
        assert_eq!(m.model_name(), "tenant/art_lora1");
        // And writes them back unchanged.
        assert_eq!(serde_json::to_value(&m).unwrap(), adapter_manifest());
    }

    #[test]
    fn only_gguf_and_adapters_are_served_by_bfi() {
        let served: Vec<&str> = [
            ArtifactFormat::Evermind,
            ArtifactFormat::Gguf,
            ArtifactFormat::Onnx,
            ArtifactFormat::Safetensors,
            ArtifactFormat::LoraAdapter,
            ArtifactFormat::HfBundle,
        ]
        .into_iter()
        .filter(|f| f.served_by_bfi())
        .map(ArtifactFormat::id)
        .collect();
        assert_eq!(served, vec!["gguf", "lora-adapter"]);
        assert!(ArtifactManifest::from_json(br#"{"id":"x","tenantId":1,"format":"tflite","architecture":"a","license":"l"}"#).is_err());
    }

    #[test]
    fn regression_a_file_path_outside_the_artifact_directory_refuses_the_manifest() {
        let file = |path: &str| ArtifactFile { path: path.into(), sha256: "aa".into(), bytes: 1, digest_alg: None };
        assert_eq!(file("sub/model.gguf").relative_path(), Ok(["sub", "model.gguf"].iter().collect::<PathBuf>()));
        // regression: a `.` segment is refused (as BuilderForce's isSafeArtifactPath does), no
        // longer normalised away.
        assert!(file("./model.gguf").relative_path().is_err());
        for bad in ["../x.gguf", "sub/../../x.gguf", "..\\x.gguf", "/etc/x.gguf", "\\\\server\\x.gguf", "C:\\x.gguf", "c:x.gguf", "", ".", "a.gguf:ads"] {
            let reason = file(bad).relative_path().unwrap_err();
            assert!(reason.starts_with(MANIFEST_FILE), "{bad:?}: {reason}");
        }
        let mut m = adapter_manifest();
        m["files"][0]["path"] = json!("../x.gguf");
        let reason = ArtifactManifest::from_json(m.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("leaves the artifact directory"), "{reason}");
    }

    #[test]
    fn regression_a_path_typescript_refuses_is_refused_not_normalised() {
        let file = |path: &str| ArtifactFile { path: path.into(), sha256: "aa".into(), bytes: 1, digest_alg: None };
        // Each was accepted (normalised) before; BuilderForce refuses each.
        for (bad, why) in [
            ("a/./b.gguf", "segment"),
            ("a//b.gguf", "segment"),
            ("a/ /b.gguf", "segment"),
            ("a/b.gguf/", "segment"),
            ("a\\b.gguf", "backslash"),
        ] {
            let reason = file(bad).relative_path().unwrap_err();
            assert!(reason.contains(why), "{bad:?}: {reason}");
        }
        assert_eq!(file("a/b/c.bin").relative_path(), Ok(["a", "b", "c.bin"].iter().collect::<PathBuf>()));
    }

    #[test]
    fn is_blank_is_rust_or_js_whitespace() {
        for blank in ["", " ", "\t\n", "\u{85}", "\u{FEFF}", "\u{A0}\u{2028}", " \u{FEFF} "] {
            assert!(is_blank(blank), "{blank:?}");
        }
        for not in ["a", " a ", "\u{200B}"] {
            assert!(!is_blank(not), "{not:?}");
        }
    }

    #[test]
    fn regression_a_control_char_or_a_unicode_blank_segment_refuses_the_path() {
        let file = |path: &str| ArtifactFile { path: path.into(), sha256: "a".repeat(64), bytes: 1, digest_alg: None };
        for (bad, why) in [
            ("a\u{0}b.gguf", "control"),
            ("a\u{1}b.gguf", "control"),
            ("a\u{1F}b.gguf", "control"),
            ("a\u{7F}b.gguf", "control"),
            ("a/\u{85}/b.gguf", "segment"),
            ("a/\u{FEFF}/b.gguf", "segment"),
            ("\u{FEFF}", "empty"),
        ] {
            let reason = file(bad).relative_path().unwrap_err();
            assert!(reason.contains(why), "{bad:?}: {reason}");
        }
        assert!(file("a/\u{200B}b.gguf").relative_path().is_ok(), "a zero-width space is not whitespace to either reader");
    }

    #[test]
    fn is_safe_artifact_id_is_ascii_word_and_dash() {
        for ok in ["base1", "legacy-1", "art_lora1", "A-Z_09"] {
            assert!(is_safe_artifact_id(ok), "{ok}");
        }
        for bad in ["", "a.b", "a b", "a/b", "..", "é", "a\u{0}"] {
            assert!(!is_safe_artifact_id(bad), "{bad:?}");
        }
        assert_eq!(tenant_model_name("b1"), "tenant/b1");
    }

    #[test]
    fn regression_an_unsafe_folder_or_a_non_hex_sha256_refuses_a_stored_manifest() {
        let mut m = adapter_manifest();
        m["id"] = json!("a.b");
        let reason = ArtifactManifest::from_json_in("a.b", m.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("is not an artifact id"), "{reason}");
        for sha in ["aa".to_string(), "A".repeat(64), "g".repeat(64), "a".repeat(65)] {
            let mut m = adapter_manifest();
            m["files"][0]["sha256"] = json!(&sha);
            let reason = ArtifactManifest::from_json_in("art_lora1", m.to_string().as_bytes()).unwrap_err();
            assert!(reason.contains("is not 64 lowercase hex"), "{sha}: {reason}");
        }
    }

    #[test]
    fn is_gguf_matches_the_extension_in_any_case() {
        let file = |path: &str| ArtifactFile { path: path.into(), sha256: String::new(), bytes: 1, digest_alg: None };
        assert!(file("m.gguf").is_gguf() && file("sub/M.GGUF").is_gguf() && file("m.GgUf").is_gguf());
        assert!(!file("m.gguf.part").is_gguf() && !file("gguf").is_gguf());
    }

    #[test]
    fn path_in_joins_a_file_inside_the_artifact() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join("m.gguf"), b"GGUF").unwrap();
        let file = |path: &str| ArtifactFile { path: path.into(), sha256: String::new(), bytes: 1, digest_alg: None };
        assert_eq!(file("sub/m.gguf").path_in(dir.path()), Ok(dir.path().join("sub").join("m.gguf")));
        assert_eq!(file("missing.gguf").path_in(dir.path()), Ok(dir.path().join("missing.gguf")), "the caller reports it missing");
    }

    #[cfg(unix)]
    #[test]
    fn regression_a_symlink_out_of_the_artifact_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let outside = root.path().join("outside.gguf");
        std::fs::write(&outside, b"GGUF").unwrap();
        let dir = root.path().join("art");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("m.gguf")).unwrap();
        let file = ArtifactFile { path: "m.gguf".into(), sha256: String::new(), bytes: 4, digest_alg: None };
        let reason = file.path_in(&dir).unwrap_err();
        assert!(reason.contains("resolves outside the artifact directory"), "{reason}");
    }

    #[test]
    fn is_trace_id_is_32_lowercase_hex() {
        assert!(is_trace_id("0123456789abcdef0123456789abcdef"));
        assert!(!is_trace_id("0123456789ABCDEF0123456789abcdef"), "uppercase");
        assert!(!is_trace_id("0123456789abcdef"), "short");
        assert!(!is_trace_id("0123456789abcdef0123456789abcdeg"), "not hex");
        assert!(!is_trace_id(""));
    }

    #[test]
    fn regression_a_stored_manifest_must_name_its_folder_list_files_and_carry_a_valid_trace() {
        let ok = adapter_manifest();
        assert!(ArtifactManifest::from_json_in("art_lora1", ok.to_string().as_bytes()).is_ok());

        // Each was accepted before (from_json has no folder); BuilderForce refuses each.
        let reason = ArtifactManifest::from_json_in("evil", ok.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("names artifact art_lora1, not this folder"), "{reason}");

        let mut empty = adapter_manifest();
        empty["files"] = json!([]);
        let reason = ArtifactManifest::from_json_in("art_lora1", empty.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("lists no files"), "{reason}");
        empty.as_object_mut().unwrap().remove("files");
        assert!(ArtifactManifest::from_json_in("art_lora1", empty.to_string().as_bytes()).unwrap_err().contains("lists no files"));

        let mut traced = adapter_manifest();
        traced["traceId"] = json!("not-a-trace");
        let reason = ArtifactManifest::from_json_in("art_lora1", traced.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("traceId"), "{reason}");
        traced["traceId"] = json!("0123456789abcdef0123456789abcdef");
        assert!(ArtifactManifest::from_json_in("art_lora1", traced.to_string().as_bytes()).is_ok());

        // regression: a size above JS's safe-integer limit was accepted; TypeScript refuses it.
        let mut huge = adapter_manifest();
        huge["files"][0]["bytes"] = json!(MAX_SAFE_BYTES);
        assert!(ArtifactManifest::from_json_in("art_lora1", huge.to_string().as_bytes()).is_ok(), "the limit itself is accepted");
        huge["files"][0]["bytes"] = json!(MAX_SAFE_BYTES + 1);
        let reason = ArtifactManifest::from_json_in("art_lora1", huge.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("is above 9007199254740991"), "{reason}");

        // The plain parse stays lenient (manifests built in memory, never read from a folder).
        assert!(ArtifactManifest::from_json(empty.to_string().as_bytes()).is_ok());
    }

    #[test]
    fn regression_digest_alg_is_read_absent_means_sha256_and_unknown_is_kept() {
        // Absent: sha256, and written back absent (a manifest round-trips unchanged).
        let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
        assert_eq!(m.files[0].digest_alg, None);
        assert_eq!(m.files[0].alg(), DigestAlg::Sha256);
        assert!(serde_json::to_value(&m).unwrap()["files"][0].get("digestAlg").is_none());

        let mut v = adapter_manifest();
        v["files"][0]["digestAlg"] = json!("sha256");
        v["files"][1]["digestAlg"] = json!("sha256-parts-32MiB");
        let m = ArtifactManifest::from_json(v.to_string().as_bytes()).unwrap();
        assert_eq!(m.files[0].alg(), DigestAlg::Sha256);
        assert_eq!(m.files[1].alg(), DigestAlg::Sha256Parts32MiB);
        assert_eq!(serde_json::to_value(&m).unwrap(), v, "written back as the TypeScript spells it");

        // regression: an unknown digestAlg no longer refuses the manifest (the model must stay
        // servable); it is kept, and written back, as the manifest spelled it.
        v["files"][1]["digestAlg"] = json!("sha512");
        let m = ArtifactManifest::from_json(v.to_string().as_bytes()).expect("an unknown digestAlg is accepted");
        assert_eq!(m.files[1].alg(), DigestAlg::Unknown("sha512".into()));
        assert_eq!(serde_json::to_value(&m).unwrap(), v, "round-trips unchanged");
    }

    #[test]
    fn provenance_json_and_summary() {
        let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
        let p = Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") };
        let v = p.to_json();
        assert_eq!(v["artifactId"], "art_lora1");
        assert_eq!(v["format"], "lora-adapter");
        assert_eq!(v["adapterOf"], "art_base1");
        assert_eq!(v["base"]["hfRepo"], "Qwen/Qwen3-0.6B");
        assert_eq!(v["license"], "apache-2.0");
        assert_eq!(v["metrics"]["scored"], true);
        assert_eq!(v["provenance"]["jobId"], "job_9");
        assert_eq!(p.summary(), "lora-adapter · qwen3 · over art_base1 · apache-2.0 · exact=0.500 rougeL=0.750");
    }

    #[test]
    fn regression_trace_id_is_read_round_tripped_and_optional() {
        // Absent (a manifest written before the field): None, and written back absent.
        let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
        assert_eq!(m.trace_id, None);
        assert!(serde_json::to_value(&m).unwrap().get("traceId").is_none());
        assert!(Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") }.to_json().get("traceId").is_none());

        // Present: read under the TypeScript name, written back unchanged, and shown in the provenance block.
        let mut v = adapter_manifest();
        v["traceId"] = json!("0123456789abcdef0123456789abcdef");
        let m = ArtifactManifest::from_json(v.to_string().as_bytes()).unwrap();
        assert_eq!(m.trace_id.as_deref(), Some("0123456789abcdef0123456789abcdef"));
        assert_eq!(serde_json::to_value(&m).unwrap(), v, "round-trips as the TypeScript spells it");
        let p = Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") };
        assert_eq!(p.to_json()["traceId"], "0123456789abcdef0123456789abcdef");
    }
}
