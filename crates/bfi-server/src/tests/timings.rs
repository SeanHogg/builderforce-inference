//! Every generating route reports the serve timings (own-model spec §4a): OpenAI and
//! Anthropic in a `timings` object beside `usage` (streams: on the final frame), Ollama in
//! its own nanosecond duration fields. All of them come from the one generation clock.

use axum::http::StatusCode;
use serde_json::Value;

use crate::engine_port::scripted::Scripted;
use crate::streaming::wire::tests::frames;
use crate::streaming::{OllamaApi, Wire};
use crate::test_support::post;
use crate::{AppState, Loaded, ServerConfig};

const CHAT: &str = r#""messages":[{"role":"user","content":"hi"}]"#;

/// A server whose model "m" answers two pieces to a 7-token prompt, `cached` of them from
/// the prefix cache, after a load of `load_ms` no response has reported yet.
fn serving_timed(cached: usize, load_ms: f64) -> AppState {
    let state = AppState::new(ServerConfig::default());
    let engine = Scripted { cached_prompt_tokens: cached, ..Scripted::saying(&["Hel", "lo"], 7) };
    let mut slot = state.inner.engine.lock();
    state.inner.install(&mut slot, Loaded { trace_id: None, name: "m".into(), engine: Box::new(engine), unreported_load_ms: load_ms, source: None, template_warning: Default::default() });
    drop(slot);
    state
}

/// Assert `t` is a served `timings` object for the scripted answer.
fn assert_timings(t: &Value, load_ms: f64, cache_hit: bool, at: &str) {
    assert_eq!(t["loadMs"].as_f64(), Some(load_ms), "{at}: {t}");
    assert!(t["firstTokenMs"].as_f64().is_some_and(|ms| ms >= 0.0), "{at}: {t}");
    assert!(t["decodeTokensPerSec"].as_f64().is_some_and(|r| r >= 0.0), "{at}: {t}");
    assert_eq!((t["promptTokens"].as_u64(), t["completionTokens"].as_u64()), (Some(7), Some(2)), "{at}: {t}");
    assert_eq!(t["cacheHit"], cache_hit, "{at}: {t}");
}

/// Assert `v` carries Ollama's duration fields (nanoseconds) and its token counts.
fn assert_ollama_durations(v: &Value, at: &str) {
    for key in ["load_duration", "prompt_eval_duration", "eval_duration", "total_duration"] {
        assert!(v[key].is_u64(), "{at} {key}: {v}");
    }
    assert!(v["total_duration"].as_u64() >= v["eval_duration"].as_u64(), "{at}: {v}");
    assert_eq!((v["prompt_eval_count"].as_u64(), v["eval_count"].as_u64()), (Some(7), Some(2)), "{at}");
    assert_eq!(v["done"], true, "{at}");
}

async fn json_of(state: &AppState, uri: &str, body: &str) -> Value {
    let (status, text) = post(state, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {text}");
    serde_json::from_str(&text).unwrap()
}

async fn frames_of(state: &AppState, uri: &str, body: &str, wire: Wire) -> Vec<Value> {
    let (status, text) = post(state, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {text}");
    frames(wire, &text)
}

#[tokio::test]
async fn whole_openai_and_anthropic_bodies_carry_timings_beside_usage() {
    let state = serving_timed(0, 0.0);
    let chat = json_of(&state, "/v1/chat/completions", &format!("{{{CHAT}}}")).await;
    assert!(chat["usage"].is_object());
    assert_timings(&chat["timings"], 0.0, false, "chat");
    let completion = json_of(&state, "/v1/completions", r#"{"prompt":"hi"}"#).await;
    assert_timings(&completion["timings"], 0.0, false, "completion");
    let message = json_of(&state, "/v1/messages", &format!("{{{CHAT}}}")).await;
    assert!(message["usage"].is_object());
    assert_timings(&message["timings"], 0.0, false, "message");
}

#[tokio::test]
async fn the_final_stream_frame_carries_the_timings() {
    let state = serving_timed(0, 0.0);
    let chat = frames_of(&state, "/v1/chat/completions", &format!("{{{CHAT},\"stream\":true}}"), Wire::OpenAiChat).await;
    let (last, rest) = chat.split_last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_timings(&last["timings"], 0.0, false, "chat stream");
    assert!(rest.iter().all(|f| f.get("timings").is_none()), "only the final chunk");

    let completion = frames_of(&state, "/v1/completions", r#"{"prompt":"hi","stream":true}"#, Wire::OpenAiCompletion).await;
    assert_timings(&completion.last().unwrap()["timings"], 0.0, false, "completion stream");

    let message = frames_of(&state, "/v1/messages", &format!("{{{CHAT},\"stream\":true}}"), Wire::Anthropic).await;
    let delta = message.iter().find(|f| f["type"] == "message_delta").unwrap();
    assert_timings(&delta["timings"], 0.0, false, "message_delta");
}

#[tokio::test]
async fn ollama_routes_fill_their_native_durations() {
    let state = serving_timed(0, 0.0);
    let generate = r#"{"prompt":"hi""#;
    for (uri, start, api) in [("/api/chat", format!("{{{CHAT}"), OllamaApi::Chat), ("/api/generate", generate.to_string(), OllamaApi::Generate)] {
        let whole = json_of(&state, uri, &format!("{start},\"stream\":false}}")).await;
        assert_ollama_durations(&whole, uri);
        assert_eq!(whole["load_duration"], 0, "{uri}: resident model");
        let streamed = frames_of(&state, uri, &format!("{start},\"stream\":true}}"), Wire::Ollama(api)).await;
        let (last, rest) = streamed.split_last().unwrap();
        assert_ollama_durations(last, uri);
        assert!(rest.iter().all(|f| f.get("eval_duration").is_none()), "{uri}: only the done line");
    }
}

#[tokio::test]
async fn regression_the_load_is_reported_by_the_first_response_only() {
    let state = serving_timed(0, 12.5);
    let first = json_of(&state, "/v1/chat/completions", &format!("{{{CHAT}}}")).await;
    assert_timings(&first["timings"], 12.5, false, "first after the load");
    let second = json_of(&state, "/v1/chat/completions", &format!("{{{CHAT}}}")).await;
    assert_timings(&second["timings"], 0.0, false, "model resident");
    let ollama = json_of(&serving_timed(0, 2.0), "/api/generate", r#"{"prompt":"hi","stream":false}"#).await;
    assert_eq!(ollama["load_duration"], 2_000_000, "{ollama}");
}

#[tokio::test]
async fn regression_a_prompt_served_from_the_prefix_cache_is_a_cache_hit() {
    let state = serving_timed(5, 0.0);
    let chat = json_of(&state, "/v1/chat/completions", &format!("{{{CHAT}}}")).await;
    assert_timings(&chat["timings"], 0.0, true, "5 of 7 prompt tokens cached");
}
