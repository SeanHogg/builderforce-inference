//! Embedding port. The index depends on this trait, never on a model crate, so it runs
//! (keyword + structure) with no embedder at all and tests use a deterministic stub.

use crate::search::Fusion;
use anyhow::Result;

/// The first field of a canonical fingerprint — the same tag builderforce-memory writes.
pub const FINGERPRINT_TAG: &str = "emb1";

/// The canonical embedding fingerprint, `emb1|vendor|model|revision|dimension|pooling|l2|raw`:
/// the one format every vector store records (builderforce-memory's
/// `formatEmbeddingFingerprint` is its TypeScript twin, and both are held to the same
/// case). Vectors stored under any other string, or none, are never compared.
pub fn embedding_fingerprint(vendor: &str, model: &str, revision: &str, dimension: usize, pooling: &str, normalised: bool) -> String {
    format!("{FINGERPRINT_TAG}|{vendor}|{model}|{revision}|{dimension}|{pooling}|{}", if normalised { "l2" } else { "raw" })
}

pub trait Embedder: Send + Sync {
    /// Model identity (`embedding_fingerprint`). Vectors are only comparable within one
    /// fingerprint, so an index keeps a set for each. Empty when the model cannot be read:
    /// the index then neither reads nor writes vectors.
    fn fingerprint(&self) -> String;
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    /// How its ranking counts beside the keyword search's: a property of the model, measured
    /// on questions about code.
    fn fusion(&self) -> Fusion {
        Fusion::EQUAL
    }
}

/// The text a chunk is embedded as: where it lives and what it is named carry as much
/// signal as the body, and the body is capped so one huge chunk cannot dominate a batch.
pub fn chunk_embedding_text(path: &str, symbol: Option<&str>, body: &str) -> String {
    const MAX_BODY_CHARS: usize = 2000;
    let body: String = body.chars().take(MAX_BODY_CHARS).collect();
    match symbol {
        Some(s) => format!("{path}\n{s}\n{body}"),
        None => format!("{path}\n{body}"),
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// The stored embedding blob is little-endian f32s: the one codec in `bfi-gguf`.
pub use bfi_gguf::{f32s_from_le as from_blob, le_bytes_of as to_blob};

#[cfg(test)]
pub mod stub {
    //! Bag-of-terms hashing embedder: deterministic, and texts sharing terms are close.
    use super::Embedder;
    use anyhow::Result;

    pub struct HashEmbedder;

    impl Embedder for HashEmbedder {
        fn fingerprint(&self) -> String {
            "test/hash-64".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0f32; 64];
                    for term in crate::terms::search_terms(t) {
                        let h = blake3::hash(term.as_bytes());
                        v[(h.as_bytes()[0] as usize) % 64] += 1.0;
                    }
                    v
                })
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_is_the_canonical_string_builderforce_memory_writes() {
        // The same cases are held in builderforce-memory's tests/embedding-fingerprint.test.ts:
        // the two repos cannot read each other's files in CI, so each hard-codes them.
        assert_eq!(
            embedding_fingerprint("bfi", "bonsai-4b-q1_0", "r2", 2560, "last-token", true),
            "emb1|bfi|bonsai-4b-q1_0|r2|2560|last-token|l2"
        );
        assert_eq!(
            embedding_fingerprint("cloudflare", "@cf/baai/bge-m3", "r1", 1024, "vendor", false),
            "emb1|cloudflare|@cf/baai/bge-m3|r1|1024|vendor|raw"
        );
    }

    #[test]
    fn blob_roundtrip_and_cosine() {
        let v = vec![1.0, -2.5, 3.25];
        assert_eq!(from_blob(&to_blob(&v)), v);
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }
}
