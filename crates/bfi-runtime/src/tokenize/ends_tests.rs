//! Which tokens end an answer ([`super::ends`]), on SentencePiece vocabularies, where a
//! control token decodes to nothing and so cannot be known by its text.

use bfi_gguf::MetaValue;

use super::spm_tests::spm_of;
use super::Tokenizer;

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// An end token and its type.
pub(crate) type End = (&'static str, i32);

/// Ordinary text; the last three tokens spell a marker.
pub(crate) const WORDS: [&str; 4] = ["\u{2581}hi", "<|", "end", "|>"];

/// Families and their end tokens, typed as in their files: the EOS, then the one a turn ends with.
pub(crate) const FAMILIES: [(&str, &[End]); 3] = [
    ("phi3", &[("<|endoftext|>", CONTROL), ("<|end|>", USER_DEFINED)]),
    ("gemma3", &[("<eos>", CONTROL), ("<end_of_turn>", CONTROL)]),
    ("llama", &[("</s>", CONTROL)]),
];

/// [`WORDS`], then `pieces` with their types; the metadata's EOS is the first of `pieces`.
fn with_pieces(pieces: &[(&str, i32)], extra: Vec<(&str, MetaValue)>) -> Tokenizer {
    let words = WORDS.map(|w| (w, NORMAL));
    let vocab: Vec<(&str, f32, i32)> = words.iter().chain(pieces).map(|&(piece, ty)| (piece, 0.0, ty)).collect();
    let eos = ("tokenizer.ggml.eos_token_id", MetaValue::U32(WORDS.len() as u32));
    spm_of(&vocab, std::iter::once(eos).chain(extra).collect())
}

/// [`WORDS`], then a family's `ends`.
pub(crate) fn family(ends: &[End]) -> Tokenizer {
    with_pieces(ends, Vec::new())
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
        for (&id, (piece, ty)) in ids.iter().zip(ends) {
            let text = if *ty == CONTROL { "" } else { *piece };
            assert_eq!(tok.decode(&[id]).unwrap(), text, "{name}: a control token has no text");
        }
    }
}

#[test]
fn regression_a_marker_counts_whatever_type_the_file_gives_it() {
    // regression: a file that types `<|im_end|>` as normal text ran to the length limit.
    for marker in ["<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>"] {
        for ty in [NORMAL, CONTROL, USER_DEFINED, UNUSED] {
            assert!(with_pieces(&[("<eos>", CONTROL), (marker, ty)], Vec::new()).is_end(5), "{marker}, token type {ty}");
        }
    }
}

#[test]
fn a_piece_that_can_be_text_counts_only_as_a_control_token() {
    for (ty, counts) in [(CONTROL, true), (USER_DEFINED, false), (NORMAL, false), (UNUSED, false)] {
        assert_eq!(with_pieces(&[("<eos>", CONTROL), ("</s>", ty)], Vec::new()).is_end(5), counts, "token type {ty}");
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
