//! Hugging Face resolve. The resumable, hashed download of a file is [`download`], and of a
//! model in one file or several [`parts`]; reading part of a remote file is [`range`]; the
//! repo listing (tree pages and their types) is [`tree`]; `Link` header paging and its
//! origin check are [`link`]; stopping a pull from outside it is [`Cancel`].

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use bfi_gguf::{ModelHeader, PartName, HEADER_HINT_BYTES};
use bfi_runtime::AliasMap;

mod cancel;
mod download;
mod link;
mod parts;
mod range;
#[cfg(test)]
mod test_server;
mod tree;

pub use cancel::Cancel;
pub use download::download_resumable;
pub use parts::{pull_into, pull_into_cancelling, pull_into_reporting};
pub(crate) use range::ranged_reader;
pub use tree::{list_repo_files, list_repo_files_at, RemoteFile};

const UA: &str = concat!("bfi/", env!("CARGO_PKG_VERSION"));

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// `org/name`, a filesystem path, or a leftover alias token.
    pub repo: String,
    pub quant: Option<String>,
}

/// Parse `repo[:quant]` after alias expansion. Windows `C:\...` is a path, not a quant.
pub fn parse_spec(raw: &str, aliases: &AliasMap) -> ModelSpec {
    let resolved = aliases
        .get(raw)
        .cloned()
        .unwrap_or_else(|| raw.to_string());
    if looks_like_path(&resolved) {
        return ModelSpec {
            repo: resolved,
            quant: None,
        };
    }
    if let Some((repo, quant)) = resolved.rsplit_once(':') {
        if !repo.is_empty() && !quant.is_empty() && !quant.contains('/') && !quant.contains('\\') {
            return ModelSpec {
                repo: repo.to_string(),
                quant: Some(quant.to_string()),
            };
        }
    }
    ModelSpec {
        repo: resolved,
        quant: None,
    }
}

pub fn looks_like_path(s: &str) -> bool {
    let p = Path::new(s);
    if p.exists() {
        return true;
    }
    s.ends_with(".gguf")
        || s.starts_with('.')
        || s.starts_with('/')
        || s.starts_with('\\')
        || (s.len() >= 2 && s.as_bytes().get(1) == Some(&b':') && !s.contains('/'))
}

pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
}

pub fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .filter(|s| !s.is_empty())
}

fn apply_auth(mut req: ureq::Request) -> ureq::Request {
    req = req.set("User-Agent", UA).timeout(hf_timeout());
    if let Some(token) = hf_token() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    req
}

/// The overall deadline of one Hub request, response-body reads included (ureq's
/// `Request::timeout`): one hour, so a stalled socket ends the pull — a server pull
/// answers 502 and frees its write slot — while a big model on a slow link still fits. It
/// is NOT an inactivity deadline: a download making progress is never cut by it.
/// `BFI_HF_TIMEOUT_MS` (positive milliseconds) overrides it, for tuning and tests.
fn hf_timeout() -> std::time::Duration {
    std::env::var("BFI_HF_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(std::time::Duration::from_millis)
        .unwrap_or(std::time::Duration::from_secs(3600))
}

/// Pick a GGUF in the repo matching `quant` (case-insensitive substring); the first part of
/// one in several.
pub fn match_quant_file<'a>(paths: &'a [String], quant: Option<&str>) -> Option<&'a str> {
    // No quant is the empty string, which every name contains.
    let quant = quant.unwrap_or_default().to_ascii_lowercase();
    let matches = |path: &&str| {
        let is_later_part = PartName::parse(path).is_some_and(|name| name.no() > 1);
        let path = path.to_ascii_lowercase();
        path.ends_with(".gguf") && path.contains(&quant) && !is_later_part
    };
    paths.iter().map(String::as_str).filter(matches).min_by_key(|path| path.len())
}

pub fn dest_path(models_dir: &Path, spec: &ModelSpec, filename: &str) -> PathBuf {
    let model_dir = spec.repo.replace('/', "--");
    models_dir
        .join(model_dir)
        .join("resolve")
        .join("main")
        .join(filename)
}

fn hf_err(repo: &str, e: ureq::Error) -> anyhow::Error {
    match &e {
        ureq::Error::Status(401, _) | ureq::Error::Status(403, _) => anyhow!(
            "Hugging Face denied {repo} (HTTP {status}). Set HF_TOKEN for gated repos.",
            status = match &e {
                ureq::Error::Status(s, _) => *s,
                _ => 0,
            }
        ),
        ureq::Error::Status(status, _) => anyhow!("Hugging Face HTTP {status} for {repo}"),
        _ => anyhow!("Hugging Face request for {repo}: {e}"),
    }
}

/// Every file of the model `spec` names, the first one first. The endpoint of
/// [`hf_endpoint`].
pub fn resolve_remote(spec: &ModelSpec) -> Result<Vec<RemoteFile>> {
    resolve_remote_at(None, spec)
}

/// [`resolve_remote`] against `endpoint` when given (a mirror, or a test's own server), so
/// no caller needs the process-global `HF_ENDPOINT`.
pub fn resolve_remote_at(endpoint: Option<&str>, spec: &ModelSpec) -> Result<Vec<RemoteFile>> {
    let endpoint = endpoint.map(str::to_string).unwrap_or_else(hf_endpoint);
    let files = list_repo_files_at(&endpoint, &spec.repo)?;
    let paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let picked = match_quant_file(&paths, spec.quant.as_deref())
        .ok_or_else(|| {
            anyhow!(
                "no GGUF matching {:?} in {}",
                spec.quant.as_deref().unwrap_or("(any)"),
                spec.repo
            )
        })?;
    parts::all_files(picked, files, &spec.repo)
}

/// The one complete pull: the model `spec` names resolved ([`resolve_remote`]) and pulled
/// into `models_dir` ([`pull_into`]). The path the model is opened by.
pub fn pull_into_store(models_dir: &Path, spec: &ModelSpec) -> Result<PathBuf> {
    pull_into(models_dir, spec, &resolve_remote(spec)?)
}

/// The header alone, by HTTP ranges of [`HEADER_HINT_BYTES`], so a fit estimate works before
/// a pull. It is that of all `files`, one model's ([`resolve_remote`]).
pub fn header_from_remote(files: &[RemoteFile]) -> Result<ModelHeader> {
    let read = |file: &RemoteFile| ModelHeader::from_reader(ranged_reader(&file.url, file.size, HEADER_HINT_BYTES));
    let first = files.first().context("the model has no files")?;
    let by_path: HashMap<&Path, &RemoteFile> = files.iter().map(|file| (Path::new(&file.path), file)).collect();
    let part = |path: &Path| match by_path.get(path) {
        Some(file) => read(file),
        None => Err(io::Error::from(io::ErrorKind::NotFound).into()),
    };
    read(first)
        .and_then(|header| header.with_parts(Path::new(&first.path), part))
        .with_context(|| format!("GGUF header from {}", first.url))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_repo_quant() {
        let empty = AliasMap::new();
        let s = parse_spec("Qwen/Qwen3-0.6B-GGUF:Q4_K_M", &empty);
        assert_eq!(s.repo, "Qwen/Qwen3-0.6B-GGUF");
        assert_eq!(s.quant.as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn parse_alias() {
        let mut aliases = AliasMap::new();
        aliases.insert(
            "qwen3:0.6b".into(),
            "Qwen/Qwen3-0.6B-GGUF:Q4_K_M".into(),
        );
        let s = parse_spec("qwen3:0.6b", &aliases);
        assert_eq!(s.repo, "Qwen/Qwen3-0.6B-GGUF");
        assert_eq!(s.quant.as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn parse_path_not_quant() {
        let empty = AliasMap::new();
        let s = parse_spec("/tmp/model.gguf", &empty);
        assert_eq!(s.repo, "/tmp/model.gguf");
        assert!(s.quant.is_none());
    }

    #[test]
    fn match_quant_prefers_named_gguf() {
        let paths = vec![
            "README.md".into(),
            "Qwen3-0.6B-Q8_0.gguf".into(),
            "Qwen3-0.6B-Q4_K_M.gguf".into(),
            "gguf/extra-Q4_K_M-imat.gguf".into(),
        ];
        assert_eq!(
            match_quant_file(&paths, Some("Q4_K_M")),
            Some("Qwen3-0.6B-Q4_K_M.gguf")
        );
        assert!(match_quant_file(&paths, Some("PTQ1_0")).is_none());
    }

    #[test]
    fn dest_follows_runtime_layout() {
        let spec = ModelSpec {
            repo: "Qwen/Qwen3-0.6B-GGUF".into(),
            quant: Some("Q4_K_M".into()),
        };
        let root = PathBuf::from("models");
        let p = dest_path(&root, &spec, "Qwen3-0.6B-Q4_K_M.gguf");
        assert_eq!(
            p,
            root.join("Qwen--Qwen3-0.6B-GGUF")
                .join("resolve")
                .join("main")
                .join("Qwen3-0.6B-Q4_K_M.gguf")
        );
    }
}
