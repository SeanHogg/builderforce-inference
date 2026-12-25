//! Randomised (fixed seed) comparison of the encoder with [`super::reference`]: every
//! pre-tokenizer, byte-level and plain-character BPE, and SentencePiece.

use super::reference::{byte_alphabet, Reference, Vocab};
use super::*;
use crate::sample::Rng;

/// Text fragments the random texts are made of.
const FRAGMENTS: [&str; 44] = [
    "a", "b", "ab", "aa", "aaaa", "abab", "the", " the", "hello", " world", "I'm", "DON'T", "1", "12345", " 42",
    "\n", "\r\n", "\n\n\n", "\t", " ", "  ", "                    ", "\u{0B}", "\u{A0}", "\u{3000}", "x=1;", "!!", "{\"k\":[1]}",
    "東京都", "你好世界", "한글", "é", "e\u{301}", "👩\u{200D}👩\u{200D}👧", "🚀", "🇫🇷", "\u{2581}", "Ġ", "<0x41>", "<", "<|", "\0", "\u{10FFFF}",
    "नमस्ते",
];

/// Specials that are prefixes of each other, share a first byte, or are not ASCII.
const SPECIALS: [&str; 11] =
    ["<|a|>", "<|a|>b", "<|a", "<|ab|>", "<s>", "<unk>", "aab", "東", "東京", "  ", "<|a|><|a|>"];

pub(super) fn below(rng: &mut Rng, n: usize) -> usize {
    ((rng.f32() * n as f32) as usize).min(n - 1)
}

fn chance(rng: &mut Rng, p: f32) -> bool {
    rng.f32() < p
}

fn random_text(rng: &mut Rng, max: usize) -> String {
    let n = below(rng, max + 1);
    // A few fragments repeated give long runs of equal pairs (ties).
    let few = chance(rng, 0.3).then(|| below(rng, FRAGMENTS.len() - 3));
    let mut text = String::new();
    for _ in 0..n {
        if chance(rng, 0.15) {
            text.push_str(SPECIALS[below(rng, SPECIALS.len())]);
        } else {
            let at = match few {
                Some(from) => from + below(rng, 3),
                None => below(rng, FRAGMENTS.len()),
            };
            text.push_str(FRAGMENTS[at]);
        }
    }
    text
}

/// A random vocab whose merges chain on `random_text`: some repeated with a later rank,
/// some whose result is no token, some bytes and characters with no token at all.
fn random_vocab(rng: &mut Rng, model: Option<&'static str>, pre: &'static str) -> Vocab {
    let name = if chance(rng, 0.5) { "Phi3" } else { "other" };
    let mut v = Vocab { model, pre, name, ..Vocab::default() };
    let unk = if chance(rng, 0.2) { "" } else { "<unk>" };
    v.push(unk, 2, 0.0);
    if model == Some("llama") || chance(rng, 0.8) {
        v.unk = Some(0);
    }
    if model == Some("gpt2") {
        for c in byte_alphabet() {
            if chance(rng, 0.98) {
                v.push(c, 1, -1.0);
            }
        }
    } else {
        for b in 0..=255u8 {
            if b.is_ascii() && chance(rng, 0.7) {
                v.push(char::from(b), 1, -1.0);
            } else if chance(rng, 0.9) {
                v.push(format!("<0x{b:02X}>"), 6, 0.0);
            }
        }
        for c in "東京好é👩\u{200D}\u{2581}".chars() {
            v.push(c, 1, -1.0);
        }
    }

    for _ in 0..60 {
        let text = random_text(rng, 4);
        let mut word: Vec<String> = match model {
            Some("gpt2") => byte_level::encode_bytes(&text).map(String::from).collect(),
            Some(_) => text.replace(' ', "\u{2581}").chars().map(String::from).collect(),
            None => text
                .chars()
                .flat_map(|c| {
                    let char_token = v.tokens.contains(&c.to_string());
                    let bytes = c.to_string().into_bytes().into_iter().map(|b| format!("<0x{b:02X}>"));
                    if char_token { vec![c.to_string()] } else { bytes.collect() }
                })
                .collect(),
        };
        for _ in 0..5 {
            if word.len() < 2 {
                break;
            }
            let i = below(rng, word.len() - 1);
            let right = word.remove(i + 1);
            v.merges.push(format!("{} {right}", word[i]));
            word[i].push_str(&right);
            if chance(rng, 0.9) {
                // Few distinct scores: SentencePiece ties.
                let score = -(below(rng, 6) as f32);
                v.push(word[i].clone(), 1, score);
            }
        }
    }
    for _ in 0..20 {
        // The same pair again (must keep its first rank), and an empty side.
        let again = v.merges[below(rng, v.merges.len())].clone();
        let at = below(rng, v.merges.len());
        v.merges.insert(at, again);
    }
    v.merges.push(" a".into());
    v.merges.push("a ".into());
    v.merges.push("no-separator".into());

    for s in SPECIALS {
        if chance(rng, 0.7) {
            v.push(s, 3 + below(rng, 2) as i32, 0.0);
        }
    }
    v.push("<|a|>", 3, 0.0); // A second id for the same text: the first wins.
    v.push("", 3, 0.0);
    v
}

fn outcome(ids: Result<Vec<u32>>) -> std::result::Result<Vec<u32>, String> {
    ids.map_err(|e| e.to_string())
}

/// Compare on random vocabs and texts; returns how many texts encoded to ids.
fn compare(seed: u64, model: Option<&'static str>, pre: &'static str) -> usize {
    compare_with(seed, model, pre, false)
}

/// [`compare`], with vocabs that turn SentencePiece's space prefix off or not.
fn compare_with(seed: u64, model: Option<&'static str>, pre: &'static str, no_space_prefix: bool) -> usize {
    let mut rng = Rng(seed);
    let mut encoded = 0;
    for round in 0..12 {
        let vocab = Vocab { no_space_prefix, ..random_vocab(&mut rng, model, pre) };
        let tok = vocab.tokenizer();
        let reference = Reference::new(&tok, &vocab);
        assert_eq!(tok.specials.split(""), reference.split_specials(""));
        assert_eq!(outcome(tok.encode("", false)), outcome(reference.encode("")));
        for case in 0..60 {
            let text = random_text(&mut rng, if case % 20 == 0 { 120 } else { 12 });
            let context = format!("{model:?} {pre} seed {seed} round {round} case {case}: {text:?}");
            assert_eq!(tok.specials.split(&text), reference.split_specials(&text), "{context}");
            let got = outcome(tok.encode(&text, false));
            assert_eq!(got, outcome(reference.encode(&text)), "{context}");
            encoded += usize::from(got.is_ok_and(|ids| !ids.is_empty()));
        }
    }
    encoded
}

#[test]
fn bpe_ids_equal_the_reference_for_every_pre_tokenizer() {
    for (seed, pre) in ["default", "gpt-2", "smollm", "llama3", "qwen2"].into_iter().enumerate() {
        for model in [Some("gpt2"), None] {
            let encoded = compare(seed as u64 + 1, model, pre);
            assert!(encoded > 300, "{model:?} {pre}: only {encoded} of 720 texts encoded");
        }
    }
}

#[test]
fn spm_ids_equal_the_reference() {
    for seed in 11..15 {
        assert!(compare(seed, Some("llama"), "default") > 600);
    }
}

#[test]
fn spm_ids_without_the_space_prefix_equal_the_reference() {
    for seed in 21..25 {
        assert!(compare_with(seed, Some("llama"), "default", true) > 600);
    }
    let mut v = Vocab { model: Some("llama"), no_space_prefix: true, ..Vocab::default() };
    ["<unk>", "a", "\u{2581}a"].iter().for_each(|t| v.push(*t, 1, 0.0));
    assert_eq!(ids(&v, "a"), Ok(vec![1]), "no prefix");
    v.no_space_prefix = false;
    assert_eq!(ids(&v, "a"), Ok(vec![2]), "the prefix merges with the letter");
}

/// One plain-character vocab with these merges (rank order) and a token per listed text.
fn plain(tokens: &[&str], merges: &[&str], unk: Option<u32>) -> Vocab {
    let mut v = Vocab { pre: "qwen2", unk, ..Vocab::default() };
    tokens.iter().for_each(|t| v.push(*t, 1, 0.0));
    v.merges = merges.iter().map(|m| m.to_string()).collect();
    v
}

fn ids(v: &Vocab, text: &str) -> std::result::Result<Vec<u32>, String> {
    let tok = v.tokenizer();
    let got = outcome(tok.encode(text, false));
    assert_eq!(got, outcome(Reference::new(&tok, v).encode(text)), "{text:?}");
    got
}

#[test]
fn ties_merge_leftmost_and_repeated_merges_keep_the_first_rank() {
    let v = plain(&["a", "b", "aa", "ab"], &["a a", "a b", "a a"], None);
    assert_eq!(ids(&v, "aaa"), Ok(vec![2, 0]));
    assert_eq!(ids(&v, "aab"), Ok(vec![2, 1]));
    // The same text from another split is another merge, with its own rank.
    let v = plain(&["a", "b", "ab", "bb", "abb"], &["b b", "ab b", "a b", "a bb"], None);
    assert_eq!(ids(&v, "abb"), Ok(vec![4]));
}

#[test]
fn a_merge_whose_result_is_no_token_is_unk_or_an_error() {
    assert_eq!(ids(&plain(&["a", "b"], &["a b"], Some(1)), "ab"), Ok(vec![1]));
    assert_eq!(ids(&plain(&["a", "b"], &["a b"], None), "ab"), Err("no vocab entry for the result of a merge".into()));
}

#[test]
fn an_empty_unknown_token_is_still_a_symbol() {
    // `z` has no token: its byte becomes the unknown token's text, which is empty.
    let v = plain(&["", "a", "b", "ab"], &[" b", "a b"], Some(0));
    assert_eq!(ids(&v, "azb"), Ok(vec![3]));
    assert_eq!(ids(&v, "zz"), Ok(vec![0, 0]));
}
