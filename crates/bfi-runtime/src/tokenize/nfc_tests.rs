//! A model whose own tokenizer applies NFC gives a decomposed character the tokens of the
//! composed one (`EmbedRecipe::nfc`).

use bfi_models::EMBED_RECIPES;

use super::reference::Vocab;
use super::*;

/// The tokens for e, é and the combining acute accent in the byte-level alphabet.
fn tokenizer(recipe: &'static EmbedRecipe) -> Tokenizer {
    let mut v = Vocab { model: Some("gpt2"), pre: "qwen2", merges: vec!["Ã ©".into()], ..Vocab::default() };
    for (token, kind) in [("<|im_end|>", 3), ("e", 1), ("Ã", 1), ("©", 1), ("Ã©", 1), ("Ì", 1), ("ģ", 1)] {
        v.push(token, kind, 0.0);
    }
    Tokenizer { embed_recipe: recipe, ..v.tokenizer() }
}

#[test]
fn regression_a_decomposed_character_has_the_tokens_of_the_composed_one() {
    // regression: "cafe" + U+0301 gave other ids than Qwen3-Embedding's tokenizer.json.
    let qwen = EMBED_RECIPES.iter().find(|r| r.nfc).unwrap();
    let ids = |recipe, text: &str| tokenizer(recipe).encode(text, false).unwrap();
    assert_eq!(ids(qwen, "\u{e9}"), [4]);
    assert_eq!(ids(qwen, "e\u{301}"), [4]);
    assert_eq!(ids(qwen, "e<|im_end|>\u{301}"), [1, 0, 5, 6], "a mark after a special token stays alone");

    // Every other model, Bonsai among them, reads the text as it is written.
    assert_eq!(ids(&EmbedRecipe::GENERAL, "e\u{301}"), [1, 5, 6]);
    assert_eq!(ids(&EmbedRecipe::GENERAL, "\u{e9}"), [4]);
}
