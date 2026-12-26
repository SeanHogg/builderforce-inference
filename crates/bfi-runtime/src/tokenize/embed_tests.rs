//! Which end token a text is embedded with, and which files are refused ([`EmbedRefusal`]).

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{MetaValue, TYPE_Q8_0};

use super::embed_weights_tests::matrix;
use super::*;

const TURN_END: u32 = 1;
const TEXT_END: u32 = 2;

fn key(name: &'static str, id: u32) -> (&'static str, MetaValue) {
    (name, MetaValue::U32(id))
}

fn text(name: &'static str, value: &str) -> (&'static str, MetaValue) {
    (name, MetaValue::String(value.into()))
}

/// `<arch>.pooling_type`: the file is for embedding, and pools the last token.
fn last_token() -> (&'static str, MetaValue) {
    key("qwen3.pooling_type", 3)
}

/// A vocabulary that holds Qwen3's end of a text (151643) and of a chat turn (151645).
const QWEN_VOCABULARY: usize = 151_646;

/// The header of a qwen3 file of `vocabulary` tokens and one Q8_0 matrix, with `keys` in it.
fn header(keys: &[(&str, MetaValue)], vocabulary: usize) -> ModelHeader {
    let mut tokens: Vec<_> = ["a", "<|im_end|>", "<|endoftext|>"].map(|t| MetaValue::String(t.into())).into();
    tokens.resize(vocabulary, MetaValue::String("x".into()));
    let mut meta: BTreeMap<String, MetaValue> = keys.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
    meta.insert("tokenizer.ggml.tokens".into(), MetaValue::Array(tokens));
    let weights = matrix("token_embd.weight", TYPE_Q8_0);
    ModelHeader::from_bytes(&write_gguf(&meta, &[weights]).unwrap()).unwrap()
}

/// [`header`] of three tokens, or of Qwen3's vocabulary where `keys` name one of its ends.
fn tokenizer(keys: &[(&str, MetaValue)]) -> Tokenizer {
    let qwen = keys.iter().any(|(k, v)| *k == "tokenizer.ggml.eos_token_id" && matches!(v, MetaValue::U32(151_643 | 151_645)));
    Tokenizer::from_header(&header(keys, if qwen { QWEN_VOCABULARY } else { 3 })).unwrap()
}

fn ids(tok: &Tokenizer) -> Vec<u32> {
    tok.embed_input("aa", 1024).unwrap().ids
}

fn refusal(tok: &Tokenizer) -> EmbedRefusal {
    EmbedRefusal::in_chain(&tok.embed_input("aa", 1024).unwrap_err()).unwrap().clone()
}

#[test]
fn an_embedding_file_that_asks_for_its_end_token_gets_it_once() {
    let eos = key("tokenizer.ggml.eos_token_id", TEXT_END);
    let tok = tokenizer(&[last_token(), eos, ("tokenizer.ggml.add_eos_token", MetaValue::Bool(true))]);
    assert_eq!(ids(&tok), [0, 0, TEXT_END]);

    // The larger Qwen3-Embedding files have no recipe of their own; their headers say the same.
    for size in ["4B", "8B"] {
        let eos = key("tokenizer.ggml.eos_token_id", 151_643);
        let tok = tokenizer(&[last_token(), eos, text("general.basename", "Qwen3-Embedding"), text("general.size_label", size)]);
        assert_eq!((ids(&tok), tok.embed_recipe().revision), (vec![0, 0, 151_643], bfi_models::EMBED_RECIPE_REVISION));
    }
}

#[test]
fn an_embedding_file_that_does_not_ask_for_its_end_token_gets_it_too() {
    let eos = key("tokenizer.ggml.eos_token_id", TEXT_END);
    assert_eq!(ids(&tokenizer(&[last_token(), eos.clone()])), [0, 0, TEXT_END]);
    let off = ("tokenizer.ggml.add_eos_token", MetaValue::Bool(false));
    assert_eq!(ids(&tokenizer(&[last_token(), eos, off])), [0, 0, TEXT_END]);
}

#[test]
fn regression_an_embedding_file_without_an_end_token_is_refused() {
    // regression: the vector was read at the last token of the text, and nothing said so.
    assert_eq!(refusal(&tokenizer(&[last_token()])), EmbedRefusal::NoEndToken);
}

#[test]
fn regression_an_embedding_file_with_the_end_of_a_chat_turn_is_refused() {
    // regression: the vector was read at <|im_end|>, and nothing said so.
    let refused = refusal(&tokenizer(&[last_token(), key("tokenizer.ggml.eos_token_id", TURN_END)]));
    assert_eq!(refused, EmbedRefusal::ChatEndToken { id: TURN_END, piece: "<|im_end|>".into() });
    let says = refused.to_string();
    assert!(says.starts_with("embedding_refused: ") && says.contains("<|im_end|> (1)") && says.contains("probably"), "{says}");
}

#[test]
fn regression_a_file_that_declares_another_pooling_is_refused() {
    // regression: a model trained for the mean of its tokens was read at the last one.
    let mean = [key("qwen3.pooling_type", 1), key("tokenizer.ggml.eos_token_id", TEXT_END)];
    assert_eq!(refusal(&tokenizer(&mean)), EmbedRefusal::Pooling(1));
}

fn pooled(value: MetaValue) -> Option<EmbedRefusal> {
    EmbedRefusal::of(&header(&[("qwen3.pooling_type", value), key("tokenizer.ggml.eos_token_id", TEXT_END)], 3))
}

#[test]
fn regression_a_pooling_type_of_the_wrong_type_is_refused() {
    // regression: a text or a fraction was read as no pooling_type at all, and a boolean as 0 or 1.
    let bad = [
        (MetaValue::String("last".into()), "a string"),
        (MetaValue::F32(3.0), "the fraction 3.0"),
        (MetaValue::Bool(true), "a boolean"),
        (MetaValue::Array(vec![MetaValue::U32(3)]), "a list"),
    ];
    for (value, named) in bad {
        let refused = pooled(value).unwrap();
        assert_eq!(refused, EmbedRefusal::MalformedPooling(named.into()));
        assert!(refused.to_string().starts_with("embedding_refused: "), "{refused}");
    }
}

#[test]
fn regression_a_negative_pooling_type_is_refused() {
    // regression: it was read as no pooling_type at all.
    assert_eq!(pooled(MetaValue::I32(-1)), Some(EmbedRefusal::MalformedPooling("-1".into())));
}

/// The refusal of a file of `vocabulary` tokens with `keys` that names `eos` as its end token.
fn ending(keys: &[(&str, MetaValue)], eos: MetaValue, vocabulary: usize) -> Option<EmbedRefusal> {
    EmbedRefusal::of(&header(&[keys, &[("tokenizer.ggml.eos_token_id", eos)]].concat(), vocabulary))
}

fn outside(named: &str, vocabulary: usize) -> Option<EmbedRefusal> {
    Some(EmbedRefusal::EndTokenOutsideVocabulary { named: named.into(), vocabulary })
}

#[test]
fn regression_an_end_token_outside_the_vocabulary_is_refused() {
    // regression: the model was fed a token it does not have.
    for keys in [&[][..], &[last_token()][..]] {
        assert_eq!(ending(keys, MetaValue::U32(2), 3), None, "the last token of the vocabulary");
        assert_eq!(ending(keys, MetaValue::U32(3), 3), outside("3", 3));
    }
    let says = outside("3", 3).unwrap().to_string();
    assert!(says.starts_with("embedding_refused: ") && says.contains("3 tokens"), "{says}");
}

#[test]
fn regression_an_end_token_too_large_for_an_id_is_not_cut_to_fit() {
    // regression: 2^32 + 151643 was read as 151643, the model's own end token.
    let model = [text("general.basename", "qwen3-embedding"), text("general.size_label", "0.6B")];
    let wraps = MetaValue::U64((1 << 32) + 151_643);
    assert_eq!(ending(&model, wraps, QWEN_VOCABULARY), outside("4295118939", QWEN_VOCABULARY));
    assert_eq!(ending(&model, MetaValue::U64(151_643), QWEN_VOCABULARY), None);
}

#[test]
fn regression_an_end_token_that_is_no_id_is_refused() {
    // regression: it was read as no end token, and the file embedded without one.
    assert_eq!(ending(&[], MetaValue::I32(-1), 3), outside("-1", 3));
    assert_eq!(ending(&[], MetaValue::String("2".into()), 3), outside("a string", 3));
}

#[test]
fn regression_a_boolean_end_token_is_refused() {
    // regression: true was read as token 1.
    assert_eq!(ending(&[], MetaValue::Bool(true), 3), outside("a boolean", 3));
}

#[test]
fn a_sentence_piece_file_that_omits_its_end_token_has_token_2_which_its_vocabulary_must_hold() {
    let sentence_piece = |vocabulary| EmbedRefusal::of(&header(&[text("tokenizer.ggml.model", "llama")], vocabulary));
    assert_eq!(sentence_piece(2), outside("2", 2));
    assert_eq!(sentence_piece(3), None);
}

#[test]
fn regression_a_model_with_a_recipe_is_embedded_with_its_own_end_token_only() {
    // regression: a conversion that names <|im_end|> got other vectors under the same revision.
    let model = [text("general.basename", "qwen3-embedding"), text("general.size_label", "0.6B"), last_token()];
    let with = |id: u32| tokenizer(&[&model[..], &[key("tokenizer.ggml.eos_token_id", id)]].concat());
    assert_eq!(ids(&with(151_643)), [0, 0, 151_643]);
    assert_eq!(with(151_643).embed_recipe().revision, if cfg!(target_arch = "wasm32") { "r3-web" } else { "r3" });

    let other = |names| EmbedRefusal::OtherEndToken { model: "qwen3-embedding-0.6b", needs: 151_643, names };
    assert_eq!(refusal(&with(151_645)), other(Some(151_645)));
    assert_eq!(refusal(&tokenizer(&model)), other(None));
}

#[test]
fn bonsai_4b_keeps_its_end_token_but_requires_a_new_index() {
    // The header of the file the app downloads, prism-ml/Bonsai-4B-gguf Bonsai-4B-Q1_0.gguf at
    // 78f2c2bacd0904ffaba24b4873ed975e5818354a: it has no pooling_type, and a chat's end token.
    let eos = key("tokenizer.ggml.eos_token_id", 151_645);
    let tok = tokenizer(&[text("general.name", "Bonsai-4B"), text("general.size_label", "4.0B"), eos]);
    assert_eq!(ids(&tok), [0, 0, 151_645]);
    let revision = if cfg!(target_arch = "wasm32") { "r4-web" } else { "r4" };
    assert_eq!(tok.embed_recipe().revision, revision);
    assert_eq!(tok.embed_recipe().revision, bfi_models::EMBED_RECIPE_REVISION);
}

#[test]
fn a_file_that_does_not_say_it_is_for_embedding_is_embedded_as_before() {
    assert_eq!(ids(&tokenizer(&[])), [0, 0], "no end token");
    assert_eq!(ids(&tokenizer(&[key("tokenizer.ggml.eos_token_id", TURN_END)])), [0, 0, TURN_END]);
}

#[test]
fn regression_qwen3_embedding_reads_1024_tokens_in_every_host() {
    // regression: the native engine read to the end of the context, bfi-node and bfi-web did not.
    let eos = key("tokenizer.ggml.eos_token_id", 151_643);
    let tok = tokenizer(&[text("general.basename", "qwen3-embedding"), text("general.size_label", "0.6B"), eos]);
    // A token per letter; a context of 32,768, then the bound of bfi-node and bfi-web.
    for bound in [32_768, 1024] {
        for (letters, read, cut) in [(1022, 1023, 0), (1023, 1024, 0), (1024, 1024, 1), (2000, 1024, 977)] {
            let input = tok.embed_input(&"a".repeat(letters), bound).unwrap();
            assert_eq!((input.ids.len(), input.cut, input.ids.last()), (read, cut, Some(&151_643)), "{letters}, {bound}");
        }
    }
    let smaller = tok.embed_input("aaaa", 3).unwrap();
    assert_eq!(smaller, EmbedInput { ids: vec![0, 0, 151_643], cut: 2 });
}

#[test]
fn a_model_without_a_limit_of_its_own_reads_to_the_hosts_bound() {
    let tok = tokenizer(&[text("general.name", "Bonsai-4B"), key("tokenizer.ggml.eos_token_id", TEXT_END)]);
    let input = tok.embed_input(&"a".repeat(2000), 32_768).unwrap();
    assert_eq!((input.ids.len(), input.cut), (2001, 0));
}

#[test]
fn only_the_cut_inputs_are_marked() {
    let mut response = serde_json::json!({ "data": [{}, {}, {}] });
    mark_cut(&mut response, &[0, 7, 0]);
    assert_eq!(response, serde_json::json!({ "data": [{}, { "cut_tokens": 7 }, {}] }));
}

#[test]
fn a_cut_text_keeps_its_end_token_and_says_what_is_left_out() {
    let tok = tokenizer(&[key("tokenizer.ggml.eos_token_id", TEXT_END)]);
    assert_eq!(tok.embed_input("aaaa", 3).unwrap(), EmbedInput { ids: vec![0, 0, TEXT_END], cut: 2 });
    assert_eq!(tok.embed_input("aa", 3).unwrap().cut, 0);
}
