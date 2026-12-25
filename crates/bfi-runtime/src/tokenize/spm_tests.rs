//! SentencePiece (`tokenizer.ggml.model = "llama"`) tests on a tiny synthetic vocab.

use super::*;
use bfi_gguf::{writer::write_gguf, MetaValue, ModelHeader};
use std::collections::BTreeMap;

/// (piece, score, token_type). Scores make `ll` merge before `llo` before `he`
/// before `▁he`, so the merge order follows the score, not the position.
const VOCAB: [(&str, f32, i32); 16] = [
    ("<unk>", 0.0, 2),
    ("<s>", 0.0, 3),
    ("</s>", 0.0, 3),
    ("<0x0A>", 0.0, 6),
    ("<0xC3>", 0.0, 6),
    ("<0xA9>", 0.0, 6),
    ("\u{2581}", -1.0, 1),
    ("h", -2.0, 1),
    ("e", -2.0, 1),
    ("l", -2.0, 1),
    ("o", -2.0, 1),
    ("he", -5.0, 1),
    ("ll", -3.0, 1),
    ("llo", -4.0, 1),
    ("\u{2581}he", -6.0, 1),
    ("<|user|>", 0.0, 3),
];

const UNK: u32 = 0;
const BOS: u32 = 1;
const EOS: u32 = 2;
const NL: u32 = 3;
const SPACE: u32 = 6;
const H: u32 = 7;
const L: u32 = 9;
const HE: u32 = 11;
const LL: u32 = 12;
const LLO: u32 = 13;
const SP_HE: u32 = 14;
const USER: u32 = 15;

fn spm_tok(extra: Vec<(&str, MetaValue)>) -> Tokenizer {
    spm_of(&VOCAB, extra)
}

/// The SentencePiece tokenizer of `vocab` with `extra` metadata.
pub(crate) fn spm_of(vocab: &[(&str, f32, i32)], extra: Vec<(&str, MetaValue)>) -> Tokenizer {
    let mut meta = BTreeMap::new();
    meta.insert("tokenizer.ggml.model".into(), MetaValue::String("llama".into()));
    meta.insert(
        "tokenizer.ggml.tokens".into(),
        MetaValue::Array(vocab.iter().map(|v| MetaValue::String(v.0.into())).collect()),
    );
    meta.insert(
        "tokenizer.ggml.scores".into(),
        MetaValue::Array(vocab.iter().map(|v| MetaValue::F32(v.1)).collect()),
    );
    meta.insert(
        "tokenizer.ggml.token_type".into(),
        MetaValue::Array(vocab.iter().map(|v| MetaValue::I32(v.2)).collect()),
    );
    for (k, v) in extra {
        meta.insert(k.to_string(), v);
    }
    let bytes = write_gguf(&meta, &[]).unwrap();
    Tokenizer::from_header(&ModelHeader::from_bytes(&bytes).unwrap()).unwrap()
}

fn no_prefix() -> Tokenizer {
    spm_tok(vec![("tokenizer.ggml.add_space_prefix", MetaValue::Bool(false))])
}

#[test]
fn merges_highest_score_first() {
    // ▁ h e l l o: ll (-3) → llo (-4) → he (-5) → ▁he (-6).
    let tok = spm_tok(vec![]);
    assert_eq!(tok.encode("hello", false).unwrap(), vec![SP_HE, LLO]);
}

#[test]
fn equal_scores_merge_leftmost() {
    let tok = no_prefix();
    assert_eq!(tok.encode("lll", false).unwrap(), vec![LL, L]);
}

#[test]
fn spaces_become_word_boundary_markers() {
    // he▁he: both `he` (leftmost first), then `▁he`.
    let tok = no_prefix();
    assert_eq!(tok.encode("he he", false).unwrap(), vec![HE, SP_HE]);
}

#[test]
fn add_space_prefix_on_and_off() {
    assert_eq!(spm_tok(vec![]).encode("he", false).unwrap(), vec![SP_HE]);
    assert_eq!(no_prefix().encode("he", false).unwrap(), vec![HE]);
}

#[test]
fn byte_fallback_and_unk() {
    let tok = no_prefix();
    // é (C3 A9) and \n are not pieces: one <0xXX> token per byte.
    let ids = tok.encode("hé\n", false).unwrap();
    assert_eq!(ids, vec![H, 4, 5, NL]);
    assert_eq!(tok.decode(&ids).unwrap(), "hé\n");
    // No piece and no byte token: unk (llama.cpp's SPM default unk id 0).
    assert_eq!(tok.encode("z", false).unwrap(), vec![UNK]);
}

#[test]
fn bos_defaults_on_and_to_id_1() {
    let tok = spm_tok(vec![]);
    assert_eq!(tok.bos(), Some(BOS));
    assert_eq!(tok.eos(), Some(EOS));
    assert_eq!(tok.encode("hello", true).unwrap(), vec![BOS, SP_HE, LLO]);
    let off = spm_tok(vec![("tokenizer.ggml.add_bos_token", MetaValue::Bool(false))]);
    assert_eq!(off.encode("hello", true).unwrap(), vec![SP_HE, LLO]);
    assert!(tok.encode("", false).unwrap().is_empty());
    assert_eq!(tok.encode("", true).unwrap(), vec![BOS]);
}

#[test]
fn space_prefix_follows_every_special_token() {
    let tok = spm_tok(vec![]);
    assert_eq!(tok.encode("he</s>he", false).unwrap(), vec![SP_HE, EOS, SP_HE]);
    assert_eq!(no_prefix().encode("he</s>he", false).unwrap(), vec![HE, EOS, HE]);
}

#[test]
fn decode_keeps_leading_space_and_silences_control_tokens() {
    let tok = spm_tok(vec![]);
    assert_eq!(tok.decode(&[BOS, SP_HE, LLO, EOS]).unwrap(), " hello");
    let mut out = Vec::new();
    tok.decode_bytes_into(SPACE, &mut out).unwrap();
    assert_eq!(out, b" ");
}

#[test]
fn phi3_specials_strip_following_whitespace() {
    // Not Phi-3: the "\n" after <|user|> is text (▁ prefix, <0x0A>, he).
    let plain = spm_tok(vec![]);
    assert_eq!(plain.encode("<|user|>\nhe", false).unwrap(), vec![USER, SPACE, NL, HE]);
    // llama.cpp marks specials RSTRIP for a model named Phi-3 (but not <s>).
    let phi3 = spm_tok(vec![("general.name", MetaValue::String("Phi3".into()))]);
    assert_eq!(phi3.encode("<|user|>\nhe", false).unwrap(), vec![USER, SP_HE]);
    assert_eq!(phi3.encode("<s>\nhe", false).unwrap(), vec![BOS, SPACE, NL, HE]);
}

#[test]
fn regression_phi3_rstrip_drops_vertical_tab_like_c_isspace() {
    // regression: RSTRIP stopped at `\v` (Rust's ASCII whitespace omits it; C isspace has it).
    let phi3 = spm_tok(vec![("general.name", MetaValue::String("Phi3".into()))]);
    assert_eq!(phi3.encode("<|user|>\u{0B}\nhe", false).unwrap(), vec![USER, SP_HE]);
}

#[test]
fn regression_unknown_type_token_is_matched_as_a_special() {
    // regression: llama.cpp's special cache includes UNKNOWN (type 2) tokens, so `<unk>`
    // in text is the one token, not its characters.
    assert_eq!(no_prefix().encode("he<unk>he", false).unwrap(), vec![HE, UNK, HE]);
}
