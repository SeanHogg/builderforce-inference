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

#[test]
fn regression_only_an_untouched_chat_can_resume_live_rows() {
    let tok = tokenizer("{% for m in messages %}{{ m.content }}{{ eos_token }}{% endfor %}");
    let mut loaded = Loaded::new(runner(false).0, tok, PrefixCache::new(1 << 20));
    let request = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":1}"#;
    let run = |loaded: &mut Loaded| {
        block_on(chat(loaded, request, &TestHost, &mut |_| Ok(()), &|| false)).unwrap();
        assert!(loaded.live.is_some());
        assert_eq!(loaded.live, loaded.prefix().last_snapshot_id());
    };
    run(&mut loaded);
    run(&mut loaded);
    loaded.model_mut().reset();
    assert_eq!(loaded.live, None);
    run(&mut loaded);
    loaded.prefix_mut().clear();
    assert_eq!(loaded.live, None);
    assert_eq!(loaded.model().n_past(), 3);
}

#[derive(Default)]
struct Listening(std::cell::RefCell<Vec<String>>);

impl Host for Listening {
    fn now_secs(&self) -> u64 {
        0
    }
    async fn yield_now(&self) {}
    fn warn(&self, problem: &str) {
        self.0.borrow_mut().push(problem.to_string());
    }
}

#[test]
fn regression_a_failing_template_is_told_to_the_host_once_per_model() {
    // regression: every request wrote it to stderr, which a browser does not have.
    let host = Listening::default();
    for models in 1..3 {
        let tok = tokenizer("{{ messages.nope() }}");
        let mut loaded = Loaded::new(runner(false).0, tok, PrefixCache::new(1 << 20));
        for _ in 0..3 {
            // The prompt made instead may be more than the toy can tokenize.
            let _ = block_on(chat(&mut loaded, r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#, &host, &mut |_| Ok(()), &|| false));
        }
        assert_eq!(host.0.borrow().len(), models, "{:?}", host.0.borrow());
        assert!(host.0.borrow()[0].contains("nope"));
    }
}

#[test]
fn regression_a_conversation_the_template_refuses_is_an_invalid_request() {
    // regression: the host was warned and the model answered another prompt.
    let host = Listening::default();
    let tok = tokenizer("{{ raise_exception('roles must alternate') }}");
    let mut loaded = Loaded::new(runner(false).0, tok, PrefixCache::new(1 << 20));
    let request = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let refused = block_on(chat(&mut loaded, request, &host, &mut |_| Ok(()), &|| false)).unwrap_err().to_string();
    assert!(refused.starts_with("invalid_request: prompt_refused: ") && refused.ends_with(": roles must alternate"), "{refused}");
    assert!(host.0.borrow().is_empty(), "{:?}", host.0.borrow());
}
