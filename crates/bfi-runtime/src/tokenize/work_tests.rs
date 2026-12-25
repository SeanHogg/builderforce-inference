//! Work counts (never wall time): rank lookups and heap comparisons of the merge, and
//! special-token bytes compared by the special split.

use super::reference::{Reference, Vocab};
use super::specials::BYTES_COMPARED;
use super::*;
use std::cell::Cell;
use std::cmp::Ordering;

thread_local! {
    static KEY_COMPARISONS: Cell<usize> = const { Cell::new(0) };
}

/// A merge rank (lowest first) that counts its comparisons.
#[derive(PartialEq, Eq)]
struct CountedRank(u32);

impl Ord for CountedRank {
    fn cmp(&self, o: &Self) -> Ordering {
        KEY_COMPARISONS.with(|n| n.set(n.get() + 1));
        o.0.cmp(&self.0)
    }
}

impl PartialOrd for CountedRank {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// `a a`, `aa aa`, … up to 64 `a`s: a run of `a` keeps merging, always with ties.
fn doubling_merges() -> Vec<String> {
    (0..6).map(|i| format!("{0} {0}", "a".repeat(1 << i))).collect()
}

/// (rank lookups, heap key comparisons) of merging `n` `a`s.
fn merge_work(n: usize) -> (usize, usize) {
    let merges = Merges::new(&doubling_merges());
    let mut merger = Merger::new();
    (0..n).for_each(|_| merger.push_char('a'));
    let lookups = Cell::new(0);
    KEY_COMPARISONS.with(|n| n.set(0));
    merger.merge(|pair, left_len| {
        lookups.set(lookups.get() + 1);
        merges.rank(pair, left_len).map(CountedRank)
    });
    assert_eq!(merger.symbols().next().map(str::len), Some(64));
    assert_eq!(merger.symbols().map(str::len).sum::<usize>(), n);
    (lookups.get(), KEY_COMPARISONS.with(Cell::get))
}

/// Rank lookups of the reference on the same run.
fn reference_lookups(n: usize) -> usize {
    let mut vocab = Vocab { pre: "qwen2", merges: doubling_merges(), ..Vocab::default() };
    (0..7).for_each(|i| vocab.push("a".repeat(1 << i), 1, 0.0));
    let tok = vocab.tokenizer();
    let reference = Reference::new(&tok, &vocab);
    let text = "a".repeat(n);
    assert_eq!(reference.bpe(&text).unwrap(), tok.encode(&text, false).unwrap());
    reference.probes.get()
}

#[test]
fn merging_looks_up_at_most_three_pairs_per_symbol() {
    for n in [100, 1_000, 10_000] {
        let (lookups, comparisons) = merge_work(n);
        eprintln!("merge n={n}: {lookups} lookups, {comparisons} heap comparisons");
        assert!(lookups <= 3 * (n - 1), "n={n}: {lookups} lookups");
        let log2 = n.ilog2() as usize + 1;
        assert!(comparisons <= 6 * n * log2, "n={n}: {comparisons} heap comparisons");
    }
    for n in [100, 1_000] {
        let lookups = reference_lookups(n);
        eprintln!("reference n={n}: {lookups} lookups");
        assert!(lookups > n * n / 4);
    }
}

#[test]
#[ignore = "slow: the quadratic reference on 10,000 symbols"]
fn reference_lookups_at_ten_thousand_symbols() {
    eprintln!("reference n=10000: {} lookups", reference_lookups(10_000));
}

/// (bytes compared now, specials tried by the reference) splitting `text` around `n` specials.
fn split_work(n: usize, text: &str) -> (usize, usize) {
    let mut vocab = Vocab::default();
    (0..n).for_each(|i| vocab.push(format!("<|reserved_special_token_{i}|>"), 3, 0.0));
    let tok = vocab.tokenizer();
    let reference = Reference::new(&tok, &vocab);
    BYTES_COMPARED.with(|n| n.set(0));
    let split = tok.specials.split(text);
    let bytes = BYTES_COMPARED.with(Cell::get);
    assert_eq!(split, reference.split_specials(text));
    (bytes, reference.tried.get())
}

#[test]
fn special_split_work_does_not_grow_with_the_number_of_specials() {
    let prose = "plain text, no special's first byte. ".repeat(300);
    let code = "if (a < b && c <= d) { <tag> <| } <|reserved_special_token_7|> ".repeat(160);
    for n in [10, 100, 1_000] {
        let (prose_bytes, prose_tried) = split_work(n, &prose);
        let (code_bytes, code_tried) = split_work(n, &code);
        eprintln!("{n} specials: prose {prose_bytes} bytes (reference {prose_tried} tries), code {code_bytes} bytes (reference {code_tried} tries)");
        assert_eq!(prose_bytes, 0);
        assert_eq!(prose_tried, n * prose.len());
        // A `<` narrows the run by binary search: log2(n) probes per byte it matches.
        let log2 = n.ilog2() as usize + 1;
        let matched = 160 * (4 + "<|".len() + "<|reserved_special_token_7|>".len());
        assert!(code_bytes <= matched * 2 * (log2 + 1), "{n} specials: {code_bytes} bytes");
    }
}
