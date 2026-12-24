//! Hugging Face resolve + resumable ranged download + sha256.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use bfi_runtime::digest::{digest_file, DigestAlg};
use bfi_runtime::AliasMap;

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
    req = req.set("User-Agent", UA);
    if let Some(token) = hf_token() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    req
}

#[derive(Debug, Deserialize)]
struct HfEntry {
    #[serde(rename = "type")]
    kind: Option<String>,
    path: String,
    size: Option<u64>,
    lfs: Option<HfLfs>,
}

#[derive(Debug, Deserialize)]
struct HfLfs {
    oid: Option<String>,
    sha256: Option<String>,
    size: Option<u64>,
}

impl HfLfs {
    fn sha256(&self) -> Option<&str> {
        self.sha256
            .as_deref()
            .or(self.oid.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone)]
pub struct RemoteFile {
    pub path: String,
    pub url: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
}

/// Pick a GGUF in the repo matching `quant` (case-insensitive substring).
pub fn match_quant_file<'a>(paths: &'a [String], quant: Option<&str>) -> Option<&'a str> {
    let ggufs: Vec<&str> = paths
        .iter()
        .map(String::as_str)
        .filter(|p| p.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    if ggufs.is_empty() {
        return None;
    }
    let Some(q) = quant.filter(|s| !s.is_empty()) else {
        return ggufs.into_iter().min_by_key(|p| p.len());
    };
    let q = q.to_ascii_lowercase();
    let mut hits: Vec<&str> = ggufs
        .iter()
        .copied()
        .filter(|p| p.to_ascii_lowercase().contains(&q))
        .collect();
    if hits.is_empty() {
        return None;
    }
    hits.sort_by_key(|p| p.len());
    hits.first().copied()
}

pub fn dest_path(models_dir: &Path, spec: &ModelSpec, filename: &str) -> PathBuf {
    let model_dir = spec.repo.replace('/', "--");
    models_dir
        .join(model_dir)
        .join("resolve")
        .join("main")
        .join(filename)
}

/// The most tree pages a listing follows (`Link: rel="next"`) before it is refused: far past
/// any real repo, so a server that never stops paginating cannot loop forever.
const MAX_TREE_PAGES: usize = 1000;

/// One page of `/api/models/<repo>/tree/<rev>`: its entries and the next page's URL.
struct TreePage {
    entries: Vec<HfEntry>,
    next: Option<String>,
}

/// Every file in `repo` (all tree pages, `Link: rel="next"` followed to the end), with its
/// size and LFS sha256 when the Hub knows them.
pub fn list_repo_files(repo: &str) -> Result<Vec<RemoteFile>> {
    let endpoint = hf_endpoint();
    collect_tree(&endpoint, repo, |url| {
        let resp = apply_auth(ureq::get(url)).call().map_err(|e| hf_err(repo, e))?;
        let next = next_link(resp.header("link")).map_err(|e| anyhow!("Hugging Face tree for {repo}: {e}"))?;
        let entries: Vec<HfEntry> = resp.into_json().context("HF tree JSON")?;
        Ok(TreePage { entries, next })
    })
}

/// [`list_repo_files`] over `fetch` (one tree page per URL): follows `next` until it is
/// absent, at most [`MAX_TREE_PAGES`] pages, else an error naming the bound. A next page on
/// another origin than `endpoint` is an error: the request carries the HF token, which never
/// goes to another host.
fn collect_tree(endpoint: &str, repo: &str, mut fetch: impl FnMut(&str) -> Result<TreePage>) -> Result<Vec<RemoteFile>> {
    let mut url = format!("{endpoint}/api/models/{repo}/tree/main?recursive=1");
    let home = origin(endpoint).ok_or_else(|| anyhow!("HF endpoint {endpoint} is not an absolute URL"))?;
    let mut out = Vec::new();
    for _ in 0..MAX_TREE_PAGES {
        let page = fetch(&url)?;
        for e in page.entries {
            if e.kind.as_deref() == Some("directory") {
                continue;
            }
            let size = e.lfs.as_ref().and_then(|l| l.size).or(e.size);
            let sha = e.lfs.as_ref().and_then(|l| l.sha256().map(|s| s.to_string()));
            let file_url = format!("{endpoint}/{repo}/resolve/main/{}", e.path);
            out.push(RemoteFile { path: e.path, url: file_url, size, sha256: sha });
        }
        match page.next {
            Some(next) if origin(&next).is_some_and(|o| o.eq_ignore_ascii_case(home)) => url = next,
            Some(next) => bail!("Hugging Face tree for {repo}: next page {next} is not on {home}; refusing to follow it"),
            None => return Ok(out),
        }
    }
    bail!("Hugging Face tree for {repo} has more than {MAX_TREE_PAGES} pages; refusing to list further")
}

/// `scheme://host[:port]` of an absolute URL; `None` for a relative or malformed one.
fn origin(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme.is_empty() || !scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) {
        return None;
    }
    let host_len = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    (host_len > 0).then(|| &url[..scheme.len() + 3 + host_len])
}

/// The `rel="next"` URL of an HTTP `Link` header (`<url>; rel="next", <url>; rel="prev"`),
/// the rel quoted or not and possibly one of several (`rel="next last"`). `Ok(None)` when
/// the header is absent or blank, or has no next link; a header that is not a list of
/// `<url>; params` links is an error, never a silent end of paging.
fn next_link(header: Option<&str>) -> Result<Option<String>> {
    let Some(mut rest) = header.filter(|h| !h.trim().is_empty()) else { return Ok(None) };
    if !rest.trim_start().starts_with('<') {
        bail!("malformed Link header {rest:?}");
    }
    while let Some(start) = rest.find('<') {
        let after = &rest[start + 1..];
        let end = after.find('>').ok_or_else(|| anyhow!("malformed Link header: unclosed <{after}"))?;
        let url = &after[..end];
        let tail = &after[end + 1..];
        let params = &tail[..tail.find('<').unwrap_or(tail.len())];
        let is_next = params.split([';', ',']).any(|p| {
            p.split_once('=').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("rel")
                    && v.trim().trim_matches('"').split_whitespace().any(|r| r.eq_ignore_ascii_case("next"))
            })
        });
        if is_next {
            return Ok(Some(url.trim().to_string()));
        }
        rest = tail;
    }
    Ok(None)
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

pub fn resolve_remote(spec: &ModelSpec) -> Result<RemoteFile> {
    let files = list_repo_files(&spec.repo)?;
    let paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let picked = match_quant_file(&paths, spec.quant.as_deref())
        .ok_or_else(|| {
            anyhow!(
                "no GGUF matching {:?} in {}",
                spec.quant.as_deref().unwrap_or("(any)"),
                spec.repo
            )
        })?;
    files
        .into_iter()
        .find(|f| f.path == picked)
        .ok_or_else(|| anyhow!("internal: lost picked file"))
}

/// GET `Range: bytes=start-end` (inclusive). Returns body bytes.
pub fn http_range(url: &str, start: u64, end: u64) -> Result<Vec<u8>> {
    let resp = apply_auth(ureq::get(url))
        .set("Range", &format!("bytes={start}-{end}"))
        .call()
        .map_err(|e| anyhow!("range GET {url}: {e}"))?;
    let mut buf = Vec::new();
    resp.into_reader()
        .read_to_end(&mut buf)
        .context("read range body")?;
    Ok(buf)
}

/// Resumable download into `dest`. Uses `.partial` + `Range` and verifies sha256 when known.
pub fn download_resumable(remote: &RemoteFile, dest: &Path) -> Result<PathBuf> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if dest.exists() {
        if let Some(expected) = remote.size {
            if dest.metadata()?.len() == expected {
                if let Some(want) = remote.sha256.as_deref() {
                    let got = sha256_file(dest)?;
                    if hashes_equal(&got, want) {
                        eprintln!("already present {}", dest.display());
                        return Ok(dest.to_path_buf());
                    }
                } else {
                    eprintln!("already present {}", dest.display());
                    return Ok(dest.to_path_buf());
                }
            }
        }
    }

    let partial = dest.with_extension("gguf.partial");
    let mut start = if partial.exists() {
        partial.metadata()?.len()
    } else {
        0
    };
    if let Some(total) = remote.size {
        if start > total {
            let _ = fs::remove_file(&partial);
            start = 0;
        }
        if start == total {
            verify_and_promote(&partial, dest, remote.sha256.as_deref())?;
            return Ok(dest.to_path_buf());
        }
    }

    let mut req = apply_auth(ureq::get(&remote.url));
    if start > 0 {
        req = req.set("Range", &format!("bytes={start}-"));
        eprintln!("resuming {} at byte {start}", remote.path);
    } else {
        eprintln!("downloading {}", remote.path);
    }

    let resp = req.call().map_err(|e| anyhow!("download {}: {e}", remote.url))?;
    let status = resp.status();
    if start > 0 && status == 200 {
        // Server ignored Range — restart.
        let _ = fs::remove_file(&partial);
        start = 0;
    }

    let mut file = if start > 0 {
        OpenOptions::new().append(true).open(&partial)?
    } else {
        if let Some(parent) = partial.parent() {
            fs::create_dir_all(parent)?;
        }
        File::create(&partial)?
    };

    let mut reader = resp.into_reader();
    let mut buf = [0u8; 64 * 1024];
    let mut written = start;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        written += n as u64;
        if let Some(total) = remote.size {
            if total > 0 && written % (8 * 1024 * 1024) < 64 * 1024 {
                let pct = (written as f64 / total as f64) * 100.0;
                eprint!("\r{:.1}%  {} / {}", pct, written, total);
            }
        }
    }
    file.flush()?;
    eprintln!();

    verify_and_promote(&partial, dest, remote.sha256.as_deref())?;
    Ok(dest.to_path_buf())
}

fn verify_and_promote(partial: &Path, dest: &Path, want: Option<&str>) -> Result<()> {
    if let Some(want) = want {
        let got = sha256_file(partial)?;
        if !hashes_equal(&got, want) {
            bail!(
                "sha256 mismatch for {}: got {got}, expected {want}",
                dest.display()
            );
        }
    }
    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(partial, dest).with_context(|| format!("rename {}", dest.display()))?;
    Ok(())
}

/// The plain sha256 of a pulled file, by the one streaming digest (`bfi_runtime::digest`).
pub fn sha256_file(path: &Path) -> Result<String> {
    digest_file(path, &DigestAlg::Sha256).with_context(|| format!("sha256 {}", path.display()))
}

fn hashes_equal(got: &str, want: &str) -> bool {
    let want = want
        .strip_prefix("sha256:")
        .unwrap_or(want)
        .trim()
        .to_ascii_lowercase();
    got.eq_ignore_ascii_case(&want)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_link_reads_the_next_rel_of_a_link_header() {
        let next = |h: Option<&str>| next_link(h).unwrap();
        assert_eq!(next(None), None, "absent header");
        assert_eq!(next(Some("")), None);
        assert_eq!(next(Some(r#"<https://hf.co/api/x?cursor=a>; rel="next""#)).as_deref(), Some("https://hf.co/api/x?cursor=a"));
        assert_eq!(next(Some("<https://hf.co/p2>; rel=next")).as_deref(), Some("https://hf.co/p2"), "unquoted rel");
        // Several links: the next one wherever it sits, never the prev / last one.
        let many = r#"<https://hf.co/p1>; rel="prev", <https://hf.co/p3?a=1,2>; rel="next", <https://hf.co/p9>; rel="last""#;
        assert_eq!(next(Some(many)).as_deref(), Some("https://hf.co/p3?a=1,2"), "a comma inside the URL is not a separator");
        assert_eq!(next(Some(r#"<https://hf.co/p4>; title="x"; rel="next last""#)).as_deref(), Some("https://hf.co/p4"));
        assert_eq!(next(Some(r#"<https://hf.co/p1>; rel="prev""#)), None, "no next");
    }

    #[test]
    fn regression_a_malformed_link_header_is_an_error_not_the_end_of_paging() {
        for bad in [r#"<https://hf.co/p2; rel="next""#, "https://hf.co/p2; rel=next", "garbage"] {
            assert!(next_link(Some(bad)).is_err(), "{bad:?}");
        }
        assert_eq!(next_link(Some("   ")).unwrap(), None, "a blank header is no header");
    }

    #[test]
    fn origin_is_scheme_and_authority() {
        assert_eq!(origin("https://hf.co/api/x?y=1"), Some("https://hf.co"));
        assert_eq!(origin("http://localhost:8080"), Some("http://localhost:8080"));
        assert_eq!(origin("https://hf.co?x"), Some("https://hf.co"));
        assert_eq!(origin("/api/x"), None, "relative");
        assert_eq!(origin("https:///x"), None, "no host");
    }

    #[test]
    fn regression_a_next_page_on_another_origin_is_refused_never_fetched() {
        let mut asked = Vec::new();
        let err = collect_tree("https://hf.test", "org/m", |url| {
            asked.push(url.to_string());
            Ok(TreePage { entries: vec![entry("a.gguf", "aa")], next: Some("https://evil.test/api/models/org/m/tree/main?cursor=2".into()) })
        })
        .unwrap_err()
        .to_string();
        assert_eq!(asked.len(), 1, "the token never goes to evil.test");
        assert!(err.contains("is not on https://hf.test"), "{err}");
        // A relative next URL is refused too (its origin cannot be judged).
        let rel = collect_tree("https://hf.test", "org/m", |_| Ok(TreePage { entries: Vec::new(), next: Some("/api/next".into()) }));
        assert!(rel.is_err());
    }

    fn entry(path: &str, sha: &str) -> HfEntry {
        HfEntry {
            kind: Some("file".into()),
            path: path.into(),
            size: Some(1),
            lfs: Some(HfLfs { oid: None, sha256: Some(sha.into()), size: Some(10) }),
        }
    }

    #[test]
    fn regression_a_paginated_tree_lists_files_from_every_page_with_their_sha256() {
        let mut asked = Vec::new();
        let files = collect_tree("https://hf.test", "org/m", |url| {
            asked.push(url.to_string());
            Ok(match asked.len() {
                1 => TreePage { entries: vec![entry("a.gguf", "aa")], next: Some("https://hf.test/api/models/org/m/tree/main?cursor=2".into()) },
                _ => TreePage { entries: vec![entry("b/Q4_K_M.gguf", "bb")], next: None },
            })
        })
        .unwrap();
        assert_eq!(asked, vec!["https://hf.test/api/models/org/m/tree/main?recursive=1", "https://hf.test/api/models/org/m/tree/main?cursor=2"]);
        let got: Vec<(&str, Option<&str>, Option<u64>)> = files.iter().map(|f| (f.path.as_str(), f.sha256.as_deref(), f.size)).collect();
        assert_eq!(got, vec![("a.gguf", Some("aa"), Some(10)), ("b/Q4_K_M.gguf", Some("bb"), Some(10))], "page 2's file and its sha256");
        assert_eq!(files[1].url, "https://hf.test/org/m/resolve/main/b/Q4_K_M.gguf");
    }

    #[test]
    fn a_tree_that_never_stops_paginating_is_refused_at_the_bound() {
        let mut pages = 0;
        let err = collect_tree("https://hf.test", "org/m", |_| {
            pages += 1;
            Ok(TreePage { entries: Vec::new(), next: Some("https://hf.test/again".into()) })
        })
        .unwrap_err()
        .to_string();
        assert_eq!(pages, MAX_TREE_PAGES);
        assert!(err.contains(&format!("more than {MAX_TREE_PAGES} pages")), "{err}");
    }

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
