//! A Hugging Face repo's file listing: the tree API's entry types, and every page of the
//! tree followed (`Link: rel="next"`, [`super::link`]) on the endpoint's own origin.

use anyhow::{anyhow, bail, Result};
use serde::Deserialize;

use super::link::{next_link_of, origin};
use super::hf_endpoint;
use super::request::{hf_err, hub_get};
use crate::StoreError;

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

/// The most tree pages a listing follows (`Link: rel="next"`) before it is refused: far past
/// any real repo, so a server that never stops paginating cannot loop forever.
const MAX_TREE_PAGES: usize = 1000;

/// One page of `/api/models/<repo>/tree/<rev>`: its entries and the next page's URL.
struct TreePage {
    entries: Vec<HfEntry>,
    next: Option<String>,
}

/// Every file in `repo` (all tree pages, `Link: rel="next"` followed to the end), with its
/// size and LFS sha256 when the Hub knows them. The endpoint of [`hf_endpoint`].
pub fn list_repo_files(repo: &str) -> Result<Vec<RemoteFile>> {
    list_repo_files_at(&hf_endpoint(), repo)
}

/// [`list_repo_files`] against `endpoint` (a mirror, or a test's own server), so no caller
/// needs the process-global `HF_ENDPOINT`.
pub fn list_repo_files_at(endpoint: &str, repo: &str) -> Result<Vec<RemoteFile>> {
    collect_tree(endpoint, repo, |url| {
        let resp = hub_get(url).call().map_err(|e| hf_err(repo, e))?;
        let next = next_link_of(&resp.all("link")).map_err(|e| StoreError::Upstream(format!("Hugging Face tree for {repo}: {e}")))?;
        let entries: Vec<HfEntry> = resp.into_json().map_err(|e| StoreError::Upstream(format!("HF tree JSON: {e}")))?;
        Ok(TreePage { entries, next })
    })
}

/// [`list_repo_files`] over `fetch` (one tree page per URL): follows `next` until it is
/// absent, at most [`MAX_TREE_PAGES`] pages, else an error naming the bound. A next page on
/// another origin than `endpoint` is an error: the request carries the HF token, which never
/// goes to another host.
///
/// This fails closed for an `HF_ENDPOINT` mirror whose `Link` header points at another
/// origin (the upstream Hub, or a CDN host): listing such a repo stops with the "is not on"
/// error past its first page rather than send the token there. Point `HF_ENDPOINT` at the
/// origin the mirror's own next links use.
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
            Some(next) => bail!(StoreError::Upstream(format!("Hugging Face tree for {repo}: next page {next} is not on {home}; refusing to follow it"))),
            None => return Ok(out),
        }
    }
    bail!(StoreError::Upstream(format!("Hugging Face tree for {repo} has more than {MAX_TREE_PAGES} pages; refusing to list further")))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
