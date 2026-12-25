//! Pre-tokenizer tests: llama.cpp's regex sequences, gap-keeping, name mapping.

use super::pretok::PreTok;
use super::*;
use bfi_gguf::{writer::write_gguf, MetaValue, ModelHeader};
use fancy_regex::Regex;
use std::collections::BTreeMap;

const SAMPLE: &str = "I'm 12345 don't\n\nstop  now";

fn split(pre: PreTok, text: &str) -> Vec<String> {
    pre.split(text).unwrap()
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn gpt2_digits_contractions_newlines() {
    // The second "\n" matches no alternative (`\s+(?!\S)` fails before "s") and is
    // kept as its own piece, as llama.cpp's `unicode_regex_split` keeps gaps.
    assert_eq!(
        split(PreTok::Gpt2, SAMPLE),
        strs(&["I", "'m", " 12345", " don", "'t", "\n", "\n", "stop", " ", " now"])
    );
    // GPT-2 contractions are lowercase only.
    assert_eq!(split(PreTok::Gpt2, "I'M"), strs(&["I", "'", "M"]));
}

#[test]
fn smollm_splits_every_digit_first() {
    assert_eq!(
        split(PreTok::Smollm, SAMPLE),
        strs(&["I", "'m", " ", "1", "2", "3", "4", "5", " don", "'t", "\n", "\n", "stop", " ", " now"])
    );
}

#[test]
fn llama3_digit_triples_newline_runs_and_case_insensitive_contractions() {
    assert_eq!(
        split(PreTok::Llama3, SAMPLE),
        strs(&["I", "'m", " ", "123", "45", " don", "'t", "\n\n", "stop", " ", " now"])
    );
    assert_eq!(split(PreTok::Llama3, "I'M"), strs(&["I", "'M"]));
}

#[test]
fn default_applies_its_four_regexes_in_sequence() {
    // Punctuation run split off; GPT-2; digit run split from its space; digit triples.
    assert_eq!(
        split(PreTok::Default, "x 1234567 hi!!"),
        strs(&["x", " ", "123", "456", "7", " hi", "!!"])
    );
}

#[test]
fn empty_text_has_no_pieces() {
    for pre in [PreTok::Default, PreTok::Gpt2, PreTok::Smollm, PreTok::Llama3, PreTok::Qwen] {
        assert!(split(pre, "").is_empty());
    }
}

#[test]
fn names_map_to_llama_cpp_pre_types() {
    assert_eq!(PreTok::from_name("qwen2"), PreTok::Qwen);
    assert_eq!(PreTok::from_name("deepseek-r1-qwen"), PreTok::Qwen);
    assert_eq!(PreTok::from_name(""), PreTok::Default);
    assert_eq!(PreTok::from_name("default"), PreTok::Default);
    assert_eq!(PreTok::from_name("gpt-2"), PreTok::Gpt2);
    assert_eq!(PreTok::from_name("smollm"), PreTok::Smollm);
    assert_eq!(PreTok::from_name("llama-bpe"), PreTok::Llama3);
    assert_eq!(PreTok::from_name("llama3"), PreTok::Llama3);
    // Unknown → GPT-2 (llama.cpp refuses to load), not the whole text as one piece.
    assert_eq!(PreTok::from_name("no-such-pre"), PreTok::Gpt2);
    assert!(PreTok::Llama3.default_add_bos() && PreTok::Llama3.ignore_merges());
    assert!(!PreTok::Qwen.default_add_bos() && !PreTok::Qwen.ignore_merges());
}

#[test]
fn regression_qwen_split_matches_the_previous_find_iter() {
    // The pre-sequence implementation: one Qwen regex, matches only.
    let old = Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").unwrap();
    for text in [SAMPLE, "hi hi\n", "  <tag> x=1.5e10;\r\n\tdone ", "naïve café 東京 42 ✓", "I'M HE'S"] {
        let want: Vec<String> = old.find_iter(text).map(|m| m.unwrap().as_str().to_string()).collect();
        assert_eq!(split(PreTok::Qwen, text), want, "{text:?}");
    }
    assert_eq!(
        split(PreTok::Qwen, SAMPLE),
        strs(&["I", "'m", " ", "1", "2", "3", "4", "5", " don", "'t", "\n\n", "stop", " ", " now"])
    );
}

/// A byte-level vocab whose `pre` is `pre`, with one whole-word token `Ġhello` that
/// the merges alone cannot build.
fn bpe_tok(pre: &str) -> Tokenizer {
    let tokens = ["h", "e", "l", "o", "Ġ", "he", "ll", "Ġhello", "hello"];
    let mut meta = BTreeMap::new();
    meta.insert(
        "tokenizer.ggml.tokens".into(),
        MetaValue::Array(tokens.iter().map(|s| MetaValue::String((*s).into())).collect()),
    );
    meta.insert(
        "tokenizer.ggml.merges".into(),
        MetaValue::Array(["h e", "l l"].iter().map(|s| MetaValue::String((*s).into())).collect()),
    );
    meta.insert("tokenizer.ggml.model".into(), MetaValue::String("gpt2".into()));
    meta.insert("tokenizer.ggml.pre".into(), MetaValue::String(pre.into()));
    meta.insert("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(0));
    let bytes = write_gguf(&meta, &[]).unwrap();
    Tokenizer::from_header(&ModelHeader::from_bytes(&bytes).unwrap()).unwrap()
}

#[test]
fn llama3_ignore_merges_emits_whole_word_tokens_and_adds_bos() {
    let tok = bpe_tok("llama-bpe");
    // `hello` and `Ġhello` are vocab entries: one token each, not merge results.
    assert_eq!(tok.encode("hello hello", false).unwrap(), vec![8, 7]);
    // llama.cpp's Llama 3 default: add_bos when the key is absent.
    assert_eq!(tok.encode("hello", true).unwrap(), vec![0, 8]);
}

#[test]
fn gpt2_runs_merges_and_no_default_bos() {
    let tok = bpe_tok("gpt-2");
    // he + ll + o, then Ġ + he + ll + o (no merge reaches the whole-word tokens).
    assert_eq!(tok.encode("hello hello", false).unwrap(), vec![5, 6, 3, 4, 5, 6, 3]);
    assert_eq!(tok.encode("hello", true).unwrap(), vec![5, 6, 3]);
}

#[test]
fn llama_cpp_group_names_map_to_their_pre_types() {
    for name in ["starcoder", "minerva-7b"] {
        assert_eq!(PreTok::from_name(name), PreTok::Smollm, "{name}");
    }
    for name in ["falcon-h1", "midm-2.0", "lfm2"] {
        assert_eq!(PreTok::from_name(name), PreTok::Llama3, "{name}");
    }
    for name in ["gigachat", "jina-v1-en", "jina-v2-es", "jina-v2-de"] {
        assert_eq!(PreTok::from_name(name), PreTok::Gpt2, "{name}");
    }
}

#[test]
fn regression_qwen_names_are_exact_not_substrings() {
    // regression: `contains("qwen")` sent any name with "qwen" in it to the Qwen regex.
    assert_eq!(PreTok::from_name("qwen2"), PreTok::Qwen);
    assert_eq!(PreTok::from_name("deepseek-r1-qwen"), PreTok::Qwen);
    assert_eq!(PreTok::from_name("qwen35"), PreTok::Qwen);
    assert_eq!(PreTok::from_name("not-a-qwen-pre"), PreTok::Gpt2);
}

#[test]
fn regression_from_header_empty_pre_runs_the_default_chain() {
    // regression: an empty `tokenizer.ggml.pre` runs llama.cpp DEFAULT (punctuation,
    // GPT-2, digit runs, then digits in threes), not GPT-2 alone.
    let tok = bpe_tok("");
    assert_eq!(tok.pre, PreTok::Default);
    assert_eq!(tok.pre.split("x=1234").unwrap(), strs(&["x", "=", "123", "4"]));
    assert_eq!(bpe_tok("default").pre, PreTok::Default);
}

#[test]
fn regression_from_header_unknown_pre_runs_gpt2() {
    // regression: an unknown name falls back to GPT-2 (digit runs kept whole).
    let tok = bpe_tok("no-such-pre");
    assert_eq!(tok.pre, PreTok::Gpt2);
    assert_eq!(tok.pre.split("x=1234").unwrap(), strs(&["x", "=", "1234"]));
}
