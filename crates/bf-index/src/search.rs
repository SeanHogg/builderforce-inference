//! Hybrid ranking — reciprocal-rank fusion of the keyword and vector lists, plus a boost
//! when a chunk's symbol IS a word of the query. Pure: the index feeds it ranked id lists.

use std::collections::HashMap;

const EXACT_SYMBOL_BOOST: f32 = 0.05;

/// How much each list counts. The two weights add up to 2 whatever `vector_weight` is, so
/// [`EXACT_SYMBOL_BOOST`] stays above anything the keyword list alone can give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fusion {
    /// RRF damping: with 60 (the standard) ranks 1 and 5 differ and 50 and 55 barely do; a
    /// smaller one lets the first ranks count for more.
    pub k: f32,
    /// The weight of the vector list over that of the keyword list.
    pub vector_weight: f32,
    /// The share of the chunks that must have a vector before the vector list counts at all.
    pub min_share: f32,
}

impl Fusion {
    /// Both lists alike: for an embedder whose lists were never measured against the keyword's.
    pub const EQUAL: Self = Self { k: 60.0, vector_weight: 1.0, min_share: 0.0 };
}

/// How a hit was found. Serialized in the shared contract's words
/// (`SemanticSearchHit.source` in `@builderforce/agent-tools`): `keyword`, `embedding`,
/// `hybrid` — the client's search tool passes it through as `via` unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Keyword,
    Embedding,
    Hybrid,
}

#[derive(Debug, Clone)]
pub struct Fused {
    pub id: i64,
    pub score: f32,
    pub source: Source,
}

/// Fuse two best-first id lists. `symbol_of` names a chunk's symbol for the exact-match boost.
pub fn fuse(
    how: Fusion,
    keyword: &[i64],
    vector: &[i64],
    query_words: &[String],
    symbol_of: impl Fn(i64) -> Option<String>,
) -> Vec<Fused> {
    let keyword_weight = 2.0 / (1.0 + how.vector_weight);
    let vector_weight = 2.0 - keyword_weight;
    let mut acc: HashMap<i64, (f32, bool, bool)> = HashMap::new();
    for (rank, id) in keyword.iter().enumerate() {
        let e = acc.entry(*id).or_default();
        e.0 += keyword_weight / (how.k + rank as f32 + 1.0);
        e.1 = true;
    }
    for (rank, id) in vector.iter().enumerate() {
        let e = acc.entry(*id).or_default();
        e.0 += vector_weight / (how.k + rank as f32 + 1.0);
        e.2 = true;
    }
    let mut out: Vec<Fused> = acc
        .into_iter()
        .map(|(id, (mut score, kw, vec))| {
            if let Some(sym) = symbol_of(id) {
                let sym = sym.to_ascii_lowercase();
                if query_words.contains(&sym) {
                    score += EXACT_SYMBOL_BOOST;
                }
            }
            let source = match (kw, vec) {
                (true, true) => Source::Hybrid,
                (true, false) => Source::Keyword,
                _ => Source::Embedding,
            };
            Fused { id, score, source }
        })
        .collect();
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agreement_beats_single_list_and_exact_symbol_wins() {
        let kw = vec![1, 2, 3];
        let vec = vec![3, 4];
        let fused = fuse(Fusion::EQUAL, &kw, &vec, &[], |_| None);
        assert_eq!(fused[0].id, 3, "in both lists");
        assert_eq!(fused[0].source, Source::Hybrid);

        let words = vec!["planlimits".to_string()];
        let fused = fuse(Fusion::EQUAL, &kw, &vec, &words, |id| (id == 2).then(|| "PlanLimits".to_string()));
        assert_eq!(fused[0].id, 2);
    }

    #[test]
    fn regression_a_better_vector_list_can_outweigh_the_keyword_list() {
        // regression: a chunk that both lists hold far down came before the nearest one by
        // meaning, whatever the embedder: the first hit was right for 23% of questions, by
        // meaning alone for 48%.
        let (kw, vec): (Vec<i64>, _) = ((1..=12).collect(), vec![19, 18, 17, 12]);
        let first = |how| fuse(how, &kw, &vec, &[], |_| None)[0].id;
        assert_eq!(first(Fusion::EQUAL), 12, "twelfth and fourth");
        let measured = Fusion { k: 10.0, vector_weight: 3.0, min_share: 0.0 };
        assert_eq!(first(measured), 19);

        // A chunk named in the query still leads the keyword list, from its last place too.
        let long: Vec<i64> = (1..=60).collect();
        let named = fuse(measured, &long, &[], &["planlimits".to_string()], |id| (id == 60).then(|| "PlanLimits".into()));
        assert_eq!(named[0].id, 60);
    }

    /// Mirrors `builderforce-memory/packages/memory/tests/fixtures/rrf-fusion.json` (the TypeScript
    /// `fusion.ts` asserts the same case): k=60, ties by id ascending.
    #[test]
    fn rrf_matches_shared_fixture() {
        let fused = fuse(Fusion::EQUAL, &[1, 2, 3], &[3, 4], &[], |_| None);
        let order: Vec<i64> = fused.iter().map(|f| f.id).collect();
        assert_eq!(order, vec![3, 1, 2, 4]);
        assert!((fused[0].score - 0.03227).abs() < 1e-4);
        assert!((fused[1].score - 0.01639).abs() < 1e-4);
    }

    #[test]
    fn source_serializes_in_the_shared_contract_vocabulary() {
        let json = |s: Source| serde_json::to_string(&s).unwrap();
        assert_eq!(json(Source::Keyword), "\"keyword\"");
        assert_eq!(json(Source::Embedding), "\"embedding\"");
        assert_eq!(json(Source::Hybrid), "\"hybrid\"");
    }
}
