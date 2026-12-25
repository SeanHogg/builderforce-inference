//! The product's side of the search test (`bench/embed-quality.mjs`): its chunks, and the rank
//! that its search gives each answer. The last argument is the JSON file to write.
//!
//! `embed_quality chunks <root> <db> <out>`
//! `embed_quality search <root> <db> <set.json> <recipe>=<vectors.f32>... <out>`
//!
//! A `.f32` file holds the chunks' vectors and then the questions', as little-endian floats.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use bf_index::embed::cosine;
use bf_index::store::Store;
use bf_index::{Embedder, Index};
use serde::{Deserialize, Serialize};

const TOP: usize = 10;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Chunk {
    path: String,
    start_line: usize,
    end_line: usize,
    /// What the product embeds for it.
    text: String,
}

#[derive(Deserialize)]
struct Query {
    query: String,
    path: String,
    line: usize,
}

#[derive(Deserialize)]
struct Set {
    queries: Vec<Query>,
    chunks: Vec<Chunk>,
}

/// Vectors that were made before, by the text.
struct Made {
    recipe: String,
    vectors: HashMap<String, Vec<f32>>,
}

impl Embedder for Made {
    fn fingerprint(&self) -> String {
        self.recipe.clone()
    }
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.vectors.get(t).cloned().with_context(|| format!("no vector for {t:?}"))).collect()
    }
}

fn open(root: &str, db: &str, embedder: Option<Arc<dyn Embedder>>) -> Result<Index> {
    let index = Index::open(&std::fs::canonicalize(root)?, Path::new(db), embedder)?;
    index.scan()?;
    index.embed_pending()?;
    Ok(index)
}

fn chunks(root: &str, db: &str) -> Result<Vec<Chunk>> {
    drop(open(root, db, None)?);
    let rows = Store::open(Path::new(db))?.unembedded("", i64::MIN, i64::MAX as usize)?;
    Ok(rows
        .into_iter()
        .map(|r| Chunk { text: r.embedding_text(), path: r.path, start_line: r.start_line, end_line: r.end_line })
        .collect())
}

/// The place of the first of `found` (path, lines) that holds the answer, from 1; 0 without one.
fn rank<'a>(q: &Query, found: impl Iterator<Item = (&'a str, usize, usize)>) -> usize {
    let holds = |(path, start, end): (&str, usize, usize)| path == q.path && (start..=end).contains(&q.line);
    found.take(TOP).position(holds).map_or(0, |i| i + 1)
}

/// The ranks that the product's search gives.
fn searched(index: &Index, set: &Set) -> Result<Vec<usize>> {
    set.queries
        .iter()
        .map(|q| {
            let hits = index.search(&q.query, TOP, None)?;
            Ok(rank(q, hits.iter().map(|h| (h.path.as_str(), h.start_line, h.end_line))))
        })
        .collect()
}

/// The ranks by the vectors alone.
fn nearest(set: &Set, vectors: &[Vec<f32>]) -> Vec<usize> {
    let (of_chunks, of_queries) = vectors.split_at(set.chunks.len());
    let one = |(q, v): (&Query, &Vec<f32>)| {
        let mut scored: Vec<(f32, &Chunk)> = of_chunks.iter().map(|c| cosine(v, c)).zip(&set.chunks).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        rank(q, scored.iter().map(|(_, c)| (c.path.as_str(), c.start_line, c.end_line)))
    };
    set.queries.iter().zip(of_queries).map(one).collect()
}

fn read_vectors(file: &str, count: usize) -> Result<Vec<Vec<f32>>> {
    let bytes = std::fs::read(file).with_context(|| format!("read {file}"))?;
    ensure!(!bytes.is_empty() && bytes.len() % (4 * count) == 0, "{file}: {} bytes for {count} vectors", bytes.len());
    let floats: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(floats.chunks_exact(floats.len() / count).map(<[f32]>::to_vec).collect())
}

fn search(root: &str, db: &str, set: &str, recipes: &[String]) -> Result<BTreeMap<String, Vec<usize>>> {
    let set: Set = serde_json::from_str(&std::fs::read_to_string(set)?)?;
    let mut ranks = BTreeMap::from([("keyword".to_string(), searched(&open(root, db, None)?, &set)?)]);
    for recipe in recipes {
        let (name, file) = recipe.split_once('=').context("a recipe is <name>=<file>")?;
        let vectors = read_vectors(file, set.chunks.len() + set.queries.len())?;
        ranks.insert(name.to_string(), nearest(&set, &vectors));
        let texts = set.chunks.iter().map(|c| &c.text).chain(set.queries.iter().map(|q| &q.query));
        let made = Made { recipe: name.to_string(), vectors: texts.cloned().zip(vectors).collect() };
        let index = open(root, db, Some(Arc::new(made)))?;
        let status = index.status();
        ensure!(status.embedded == status.chunks && status.chunks == set.chunks.len(), "{name}: {status:?}");
        ranks.insert(format!("{name} + keyword"), searched(&index, &set)?);
    }
    Ok(ranks)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (out, args) = args.split_last().context("no arguments")?;
    let json = match args {
        [what, root, db] if what == "chunks" => serde_json::to_string(&chunks(root, db)?)?,
        [what, root, db, set, recipes @ ..] if what == "search" => serde_json::to_string(&search(root, db, set, recipes)?)?,
        _ => bail!("see the head of this example"),
    };
    Ok(std::fs::write(out, json)?)
}
