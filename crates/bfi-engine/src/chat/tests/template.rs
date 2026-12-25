//! What of the model's chat template reaches the model.

use bfi_gguf::{writer::write_gguf, MetaValue, ModelHeader};
use serde_json::Value;

use super::*;
use crate::loader::tokenizer_for;

/// `</s>`, `h`, `i` and fillers up to the toy's vocabulary; the first ends a turn.
fn tokenizer(template: &str) -> bfi_runtime::Tokenizer {
    let tokens = ["</s>", "h", "i"].map(String::from).into_iter().chain((3..V).map(|i| format!("t{i}")));
    let types = (0..V).map(|i| MetaValue::I32(if i == 0 { 3 } else { 1 }));
    let meta = [
        ("tokenizer.ggml.model", MetaValue::String("gpt2".into())),
        ("tokenizer.ggml.tokens", MetaValue::Array(tokens.map(MetaValue::String).collect())),
        ("tokenizer.ggml.token_type", MetaValue::Array(types.collect())),
        ("tokenizer.ggml.eos_token_id", MetaValue::U32(0)),
        ("tokenizer.chat_template", MetaValue::String(template.into())),
    ];
    let meta = meta.map(|(key, value)| (key.to_string(), value)).into();
    tokenizer_for(&ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap()).unwrap()
}

#[test]
fn regression_the_end_of_turn_text_of_a_template_reaches_the_prompt() {
    // regression: the template was given an empty `eos_token`, so no turn of the prompt ended.
    let tok = tokenizer("{% for m in messages %}{{ m.content }}{{ eos_token }}{% endfor %}");
    let mut loaded = Loaded::new(runner(false).0, tok, PrefixCache::new(1 << 20));
    let request = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":1}"#;
    let reply = block_on(chat(&mut loaded, request, &TestHost, &mut |_| Ok(()), &|| false)).unwrap();
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["usage"]["prompt_tokens"], 3, "{reply}");
    assert_eq!(loaded.prefix.lookup(&[1, 2, 0]).map(|hit| hit.matched), Some(3), "h, i, </s>");
}
