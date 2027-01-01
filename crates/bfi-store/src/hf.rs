//! Hugging Face resolve. The resumable, hashed download of a file is [`download`], and of a
//! model in one file or several [`parts`]; reading part of a remote file is [`range`]; the
//! repo listing (tree pages and their types) is [`tree`]; `Link` header paging and its
//! origin check are [`link`]; stopping a pull from outside it is [`Cancel`], and
//! following it [`Progress`]; the room it needs is asked for in [`space`]; every request is
//! made in [`request`].

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use bfi_gguf::{ModelHeader, HEADER_HINT_BYTES};
use bfi_runtime::manifest::{is_hf_repo, is_tenant_dir_name};
use bfi_runtime::AliasMap;

use crate::StoreError;

mod cancel;
mod download;
mod link;
mod parts;
mod range;
mod request;
mod space;
#[cfg(test)]
mod test_server;
mod tree;
mod watch;

pub use bfi_runtime::match_quant_file;
pub use cancel::Cancel;
pub use download::download_resumable;
pub use parts::{pull_into, pull_into_watching};
pub(crate) use range::ranged_reader;
pub use request::hf_token;
pub use tree::{list_repo_files, list_repo_files_at, RemoteFile};
pub use watch::Progress;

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

/// Whether `name` is a Hub repo that can be pulled, `org/name`: then it is one folder in the
/// store, and only a path in a request. Never one of `tenant/`: that name is a tenant
/// artifact's in the store, so the model could not be used by it.
pub fn is_repo_id(name: &str) -> bool {
    is_hf_repo(name) && !name.split('/').next().is_some_and(is_tenant_dir_name)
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

pub fn dest_path(models_dir: &Path, spec: &ModelSpec, filename: impl AsRef<Path>) -> PathBuf {
    let model_dir = spec.repo.replace('/', "--");
    models_dir
        .join(model_dir)
        .join("resolve")
        .join("main")
        .join(filename)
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
            StoreError::NotFound(format!(
                "no GGUF matching {:?} in {}",
                spec.quant.as_deref().unwrap_or("(any)"),
                spec.repo
            ))
        })?;
    parts::all_files(picked, files, &spec.repo)
}

/// Whether the Hub gave a sha256 for every one of `files`: a pull checks each by it, and is
/// never called verified when one has none.
pub fn all_have_digests(files: &[RemoteFile]) -> bool {
    files.iter().all(|file| file.sha256.is_some())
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
    fn regression_a_repo_of_the_tenant_folders_name_is_not_one_to_pull() {
        // regression: it was downloaded, and then no name found it.
        for refused in ["tenant/foo", "Tenant/foo", "tenant./foo", "foo", "org/../foo"] {
            assert!(!is_repo_id(refused), "{refused}");
        }
        for repo in ["org/tenant", "tenants/foo", "Qwen/Qwen3-0.6B-GGUF"] {
            assert!(is_repo_id(repo), "{repo}");
        }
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
    fn one_file_without_a_digest_leaves_a_pull_unverified() {
        let file = |sha256: Option<&str>| RemoteFile { path: "m.gguf".into(), url: String::new(), size: None, sha256: sha256.map(str::to_string) };
        assert!(all_have_digests(&[file(Some("ab")), file(Some("cd"))]));
        assert!(!all_have_digests(&[file(Some("ab")), file(None)]));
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
