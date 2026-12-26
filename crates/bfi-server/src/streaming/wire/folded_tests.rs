//! `prompt_folded` on every chat envelope, and on none of an accepted conversation's.

use serde_json::{json, Value};

use super::tests::{frames, WIRES};
use super::{anthropic_envelope, completion_envelope, ollama_body, OllamaApi, Usage, Wire};
use crate::engine_port::scripted::Scripted;
use crate::test_support::{post, serving_engine};

#[test]
fn regression_the_closing_frame_of_every_wire_says_a_folded_prompt() {
    let usage = Usage { prompt_folded: true, ..Usage::counts(4, 2) };
    for wire in WIRES {
        let all = frames(wire, &wire.whole("m", "hi", usage));
        let said: Vec<&Value> = all.iter().filter(|f| f.get("prompt_folded").is_some()).collect();
        assert_eq!(said.len(), 1, "{wire:?}: {all:?}");
        assert_eq!(said[0]["prompt_folded"], true, "{wire:?}");
        if wire == Wire::Anthropic {
            assert_eq!(said[0]["type"], "message_delta");
        }
    }
    assert_eq!(anthropic_envelope("m", json!([]), Some("end_turn"), usage)["prompt_folded"], true);
    assert_eq!(completion_envelope("m", "hi", Some("stop"), Some(usage))["prompt_folded"], true);
    assert_eq!(ollama_body(OllamaApi::Chat, "m", "hi", Some(usage))["prompt_folded"], true);
}

/// Takes no `system` turn, so a request with one is folded.
const NO_SYSTEM: &str = "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}{% endif %}ok";

const TOOLS: &str = r#","tools":[{"type":"function","function":{"name":"f","parameters":{}}}]"#;

/// Every chat route's answer to a conversation opening as `role`: whole, streamed, and
/// with tools on. Tools put a system turn ahead of the messages.
async fn answers(role: &str, tools: &str) -> Vec<(String, String)> {
    let state = serving_engine(Scripted { template: NO_SYSTEM, ..Scripted::saying(&["Hel", "lo"], 7) });
    let mut out = Vec::new();
    for route in ["/v1/chat/completions", "/v1/messages", "/api/chat"] {
        for stream in [false, true] {
            let body = format!(r#"{{"messages":[{{"role":"{role}","content":"hi"}}],"stream":{stream}{tools}}}"#);
            let (status, text) = post(&state, route, &body).await;
            assert!(status.is_success(), "{route}: {text}");
            out.push((format!("{route} stream={stream}"), text));
        }
    }
    out
}

#[tokio::test]
async fn regression_every_chat_route_says_a_folded_prompt() {
    for (at, text) in answers("system", "").await {
        assert_eq!(text.matches(r#""prompt_folded":true"#).count(), 1, "{at}: {text}");
    }
    // Ollama's route takes no tools.
    for (at, text) in answers("user", TOOLS).await.into_iter().filter(|(at, _)| !at.starts_with("/api/")) {
        assert_eq!(text.matches(r#""prompt_folded":true"#).count(), 1, "{at}: {text}");
    }
}

#[tokio::test]
async fn regression_accepted_and_raw_prompts_keep_their_envelopes() {
    for (at, text) in answers("user", "").await {
        assert!(!text.contains("prompt_folded"), "{at}: {text}");
    }
    let state = serving_engine(Scripted { template: NO_SYSTEM, ..Scripted::saying(&["a"], 7) });
    for route in ["/v1/completions", "/api/generate"] {
        for stream in [false, true] {
            let (status, text) = post(&state, route, &format!(r#"{{"prompt":"hi","stream":{stream}}}"#)).await;
            assert!(status.is_success(), "{route}: {text}");
            assert!(!text.contains("prompt_folded"), "{route}: {text}");
        }
    }
}
