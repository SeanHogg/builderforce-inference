//! `prompt_folded`: what a turn's envelopes say of a folded prompt, and what the message
//! text a server folds still holds.

use super::*;
use crate::tokenize::Tokenizer;

/// Takes only a `user` first turn, so a `system` message makes it fold.
const NO_SYSTEM: &str = "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}{% endif %}ok";

/// The completion and the chunks of a one-token streamed answer with a usage chunk.
fn envelopes(first_role: &str) -> (Value, Vec<Value>) {
    let request = json!({
        "messages": [{ "role": first_role, "content": "hi" }],
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": 0
    });
    let plan = ChatRequest::from_json(&request.to_string()).unwrap().plan(NO_SYSTEM).unwrap();
    let tok = Tokenizer::from_parts(vec!["a".into(), "<|im_end|>".into()], vec![]);
    let mut turn = ChatTurn::new(&plan, &[0], 100, "c".into(), 0).unwrap();
    let mut chunks = turn.accept_token(0, &tok).1;
    chunks.extend(turn.accept_token(1, &tok).1);
    let parse = |s: &String| serde_json::from_str::<Value>(s).unwrap();
    (parse(&turn.completion_json()), chunks.iter().map(parse).collect())
}

#[test]
fn mark_folded_adds_the_field_only_where_folded() {
    let mut body = json!({ "usage": {} });
    mark_folded(&mut body, false);
    assert_eq!(body, json!({ "usage": {} }));
    mark_folded(&mut body, true);
    assert_eq!(body, json!({ "usage": {}, "prompt_folded": true }));
}

#[test]
fn regression_a_folded_turn_says_so_on_its_completion_final_and_usage_chunks() {
    let (done, chunks) = envelopes("system");
    assert_eq!(done["prompt_folded"], true, "{done}");
    assert!(done["usage"].get("prompt_folded").is_none(), "beside usage, not in it: {done}");
    let (content, closing) = chunks.split_at(chunks.len() - 2);
    for chunk in closing {
        assert_eq!(chunk["prompt_folded"], true, "{chunk}");
    }
    assert!(content.iter().all(|c| c.get("prompt_folded").is_none()), "{content:?}");
}

#[test]
fn regression_an_accepted_turns_envelopes_keep_their_shape() {
    let (done, chunks) = envelopes("user");
    for body in chunks.iter().chain([&done]) {
        assert!(body.get("prompt_folded").is_none(), "{body}");
    }
}

#[test]
fn a_calls_id_is_kept_only_where_asked_for() {
    let calls = json!([{ "id": "call_1", "function": { "name": "read" } }, { "function": { "name": "list" } }]);
    let message = IncomingMessage { tool_calls: Some(calls), ..Default::default() };
    let ids = |value: Value| -> Vec<Option<Value>> {
        value["tool_calls"].as_array().unwrap().iter().map(|call| call.get("id").cloned()).collect()
    };
    assert_eq!(ids(message.template_value()), [None, None]);
    assert_eq!(ids(message.template_value_keeping(true)), [Some(json!("call_1")), None]);
}

#[test]
fn regression_server_messages_keep_an_assistants_call_text() {
    let request = json!({ "messages": [
        { "role": "assistant", "content": "on it", "tool_calls": [
            { "id": "call_1", "type": "function", "function": { "name": "read", "arguments": "{}" } }
        ] },
        { "role": "assistant", "content": null, "tool_calls": [{ "function": { "name": "list" } }] }
    ] });
    let messages = to_chat_messages(&ChatRequest::from_json(&request.to_string()).unwrap().messages);
    assert!(messages[0].content.starts_with("on it\n"), "{}", messages[0].content);
    assert!(messages[0].content.contains("\"name\":\"read\""), "{}", messages[0].content);
    assert!(messages[1].content.contains("\"name\":\"list\""), "{}", messages[1].content);
}
