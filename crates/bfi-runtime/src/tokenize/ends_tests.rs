//! Which tokens end an answer ([`super::ends`]), on SentencePiece vocabularies, where a
//! control token decodes to nothing and so cannot be known by its text.

use bfi_gguf::MetaValue;

use super::spm_tests::spm_of;
use super::Tokenizer;

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// Ordinary text; the last three tokens spell a marker.
pub(crate) const WORDS: [&str; 4] = ["\u{2581}hi", "<|", "end", "|>"];

/// Families and their end tokens: the EOS, then the one a turn ends with.
pub(crate) const FAMILIES: [(&str, &[&str]); 3] = [
    ("phi3", &["<|endoftext|>", "<|end|>"]),
    ("gemma3", &["<eos>", "<end_of_turn>"]),
    ("llama", &["</s>"]),
];

/// [`WORDS`], then `pieces` with their types; the metadata's EOS is the first of `pieces`.
fn with_pieces(pieces: &[(&str, i32)], extra: Vec<(&str, MetaValue)>) -> Tokenizer {
    let words = WORDS.map(|w| (w, NORMAL));
    let vocab: Vec<(&str, f32, i32)> = words.iter().chain(pieces).map(|&(piece, ty)| (piece, 0.0, ty)).collect();
    let eos = ("tokenizer.ggml.eos_token_id", MetaValue::U32(WORDS.len() as u32));
    spm_of(&vocab, std::iter::once(eos).chain(extra).collect())
}

/// [`WORDS`], then a family's `ends` as control tokens.
pub(crate) fn family(ends: &[&str]) -> Tokenizer {
    with_pieces(&ends.iter().map(|&e| (e, CONTROL)).collect::<Vec<_>>(), Vec::new())
}

fn end_ids(tok: &Tokenizer) -> Vec<u32> {
    (0..tok.n_vocab() as u32).filter(|&id| tok.is_end(id)).collect()
}

#[test]
fn regression_each_family_s_end_tokens_are_known_by_id() {
    for (name, ends) in FAMILIES {
        let tok = family(ends);
        let ids: Vec<u32> = (WORDS.len()..tok.n_vocab()).map(|id| id as u32).collect();
        assert_eq!(end_ids(&tok), ids, "{name}");
        assert_eq!(tok.decode(&ids).unwrap(), "", "{name}: a control token has no text");
    }
}

#[test]
fn a_piece_counts_only_as_a_marker() {
    for (ty, counts) in [(CONTROL, true), (USER_DEFINED, true), (NORMAL, false), (UNUSED, false)] {
        let tok = with_pieces(&[("<eos>", CONTROL), ("<|end|>", ty)], Vec::new());
        assert_eq!(tok.is_end(5), counts, "token type {ty}");
    }
}

#[test]
fn gemma_s_strikethrough_tag_ends_nothing() {
    let tok = with_pieces(&[("<eos>", CONTROL), ("<end_of_turn>", CONTROL), ("</s>", USER_DEFINED)], Vec::new());
    assert_eq!(end_ids(&tok), [4, 5]);
}

#[test]
fn the_metadata_names_end_tokens_no_list_knows() {
    let pieces = [("<eos>", CONTROL), ("<turn-over>", CONTROL), ("<message-over>", CONTROL), ("<other>", CONTROL)];
    let named = vec![
        ("tokenizer.ggml.eot_token_id", MetaValue::U32(5)),
        ("tokenizer.ggml.eom_token_id", MetaValue::U32(6)),
    ];
    assert_eq!(end_ids(&with_pieces(&pieces, named)), [4, 5, 6]);
}

#[test]
fn a_vocabulary_without_types_goes_by_the_piece() {
    let tok = Tokenizer::from_parts(["a", "<|im_end|>", "end"].map(String::from).to_vec(), Vec::new());
    assert_eq!(end_ids(&tok), [1]);
}
