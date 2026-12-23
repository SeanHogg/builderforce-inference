//! The frames of each streaming API: OpenAI chat / completion SSE, Anthropic Messages
//! events, Ollama NDJSON.

use bfi_runtime::openai::chunk_value;
use serde_json::{json, Value};

use crate::handlers::now_secs;

/// The frame format of one streaming API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAiChat,
    OpenAiCompletion,
    Anthropic,
    OllamaChat,
    OllamaGenerate,
}

/// Token counts of a finished generation, for the closing frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

impl Wire {
    pub(crate) fn content_type(self) -> &'static str {
        match self {
            Wire::OllamaChat | Wire::OllamaGenerate => "application/x-ndjson",
            _ => "text/event-stream",
        }
    }

    /// Frames before the first text. `prompt_tokens` is the processed prompt's length,
    /// where the API reports it up front (Anthropic `message_start.usage`).
    pub(crate) fn start(self, model: &str, prompt_tokens: usize) -> String {
        match self {
            Wire::OpenAiChat => sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({ "role": "assistant" }), None)),
            Wire::Anthropic => {
                let block = json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } });
                format!("{}{}", anthropic_message_start(model, prompt_tokens), event("content_block_start", &block))
            }
            Wire::OpenAiCompletion | Wire::OllamaChat | Wire::OllamaGenerate => String::new(),
        }
    }

    /// A whole stream at once: start, the finished text, end. A request whose text is
    /// only known at the end (tools enabled, no tool call) streams this same shape.
    pub(crate) fn whole(self, model: &str, text: &str, usage: Usage) -> String {
        let piece = if text.is_empty() { String::new() } else { self.text(model, text) };
        format!("{}{piece}{}", self.start(model, usage.prompt_tokens), self.end(model, usage))
    }

    /// One piece of generated text.
    pub(crate) fn text(self, model: &str, text: &str) -> String {
        match self {
            Wire::OpenAiChat => sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({ "content": text }), None)),
            Wire::OpenAiCompletion => sse(&completion_chunk(model, text, None)),
            Wire::Anthropic => event(
                "content_block_delta",
                &json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
            ),
            Wire::OllamaChat => ndjson(&json!({ "model": model, "message": { "role": "assistant", "content": text }, "done": false })),
            Wire::OllamaGenerate => ndjson(&json!({ "model": model, "response": text, "done": false })),
        }
    }

    /// Frames after the last text, with the generation's token counts where the API
    /// reports them (Anthropic `message_delta.usage`, Ollama's `done` line).
    pub(crate) fn end(self, model: &str, usage: Usage) -> String {
        let Usage { prompt_tokens, completion_tokens } = usage;
        match self {
            Wire::OpenAiChat => {
                format!("{}data: [DONE]\n\n", sse(&chunk_value("chatcmpl-bfi", now_secs(), model, json!({}), Some("stop"))))
            }
            Wire::OpenAiCompletion => format!("{}data: [DONE]\n\n", sse(&completion_chunk(model, "", Some("stop")))),
            Wire::Anthropic => {
                let delta = json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "end_turn" },
                    "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens }
                });
                format!(
                    "{}{}{}",
                    event("content_block_stop", &json!({ "type": "content_block_stop", "index": 0 })),
                    event("message_delta", &delta),
                    event("message_stop", &json!({ "type": "message_stop" }))
                )
            }
            Wire::OllamaChat => ndjson(&json!({
                "model": model, "message": { "role": "assistant", "content": "" }, "done": true,
                "prompt_eval_count": prompt_tokens, "eval_count": completion_tokens
            })),
            Wire::OllamaGenerate => ndjson(&json!({
                "model": model, "response": "", "done": true,
                "prompt_eval_count": prompt_tokens, "eval_count": completion_tokens
            })),
        }
    }

    /// A generation that failed after the stream started (the status is already sent),
    /// in each API's error shape.
    pub(crate) fn error(self, msg: &str) -> String {
        match self {
            Wire::Anthropic => event("error", &json!({ "type": "error", "error": { "type": "api_error", "message": msg } })),
            Wire::OllamaChat | Wire::OllamaGenerate => ndjson(&json!({ "error": msg })),
            Wire::OpenAiChat | Wire::OpenAiCompletion => {
                format!("{}data: [DONE]\n\n", sse(&json!({ "error": { "message": msg, "type": "server_error" } })))
            }
        }
    }
}

/// The Anthropic `message_start` event, shared by text and tool-use streams.
pub(crate) fn anthropic_message_start(model: &str, input_tokens: usize) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_bfi", "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": null, "usage": { "input_tokens": input_tokens, "output_tokens": 0 }
        }
    });
    event("message_start", &start)
}

fn completion_chunk(model: &str, text: &str, finish: Option<&str>) -> Value {
    json!({
        "id": "cmpl-bfi",
        "object": "text_completion",
        "model": model,
        "choices": [{ "index": 0, "text": text, "finish_reason": finish }]
    })
}

fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}

pub(crate) fn event(name: &str, v: &Value) -> String {
    format!("event: {name}\ndata: {v}\n\n")
}

fn ndjson(v: &Value) -> String {
    format!("{v}\n")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const WIRES: [Wire; 5] = [Wire::OpenAiChat, Wire::OpenAiCompletion, Wire::Anthropic, Wire::OllamaChat, Wire::OllamaGenerate];

    /// Every frame of `body` parsed: SSE `data:` payloads, or NDJSON lines.
    pub(crate) fn frames(wire: Wire, body: &str) -> Vec<Value> {
        let lines = body.lines().filter(|l| !l.is_empty());
        match wire {
            Wire::OllamaChat | Wire::OllamaGenerate => lines.map(|l| serde_json::from_str(l).unwrap()).collect(),
            _ => lines
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .map(|d| serde_json::from_str(d).unwrap())
                .collect(),
        }
    }

    /// The text a client reassembles from the frames.
    pub(crate) fn text_of(wire: Wire, frames: &[Value]) -> String {
        frames
            .iter()
            .filter_map(|f| match wire {
                Wire::OpenAiChat => f["choices"][0]["delta"]["content"].as_str().map(String::from),
                Wire::OpenAiCompletion => f["choices"][0]["text"].as_str().map(String::from),
                Wire::Anthropic => f["delta"]["text"].as_str().map(String::from),
                Wire::OllamaChat => f["message"]["content"].as_str().map(String::from),
                Wire::OllamaGenerate => f["response"].as_str().map(String::from),
            })
            .collect()
    }

    #[test]
    fn every_wire_frames_pieces_a_client_reassembles() {
        let usage = Usage { prompt_tokens: 11, completion_tokens: 7 };
        for wire in WIRES {
            let body = format!("{}{}{}{}", wire.start("m", 11), wire.text("m", "Hel"), wire.text("m", "lo \"x\""), wire.end("m", usage));
            let f = frames(wire, &body);
            assert_eq!(text_of(wire, &f), "Hello \"x\"", "{wire:?}");
            match wire {
                Wire::OpenAiChat | Wire::OpenAiCompletion => {
                    assert!(body.ends_with("data: [DONE]\n\n"), "{wire:?}");
                    assert_eq!(f.last().unwrap()["choices"][0]["finish_reason"], "stop");
                }
                Wire::Anthropic => {
                    for e in ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"] {
                        assert!(body.contains(&format!("event: {e}\n")), "{e}");
                    }
                }
                Wire::OllamaChat | Wire::OllamaGenerate => {
                    assert_eq!(f.last().unwrap()["done"], true);
                    assert!(f[..f.len() - 1].iter().all(|x| x["done"] == false));
                }
            }
        }
    }

    #[test]
    fn closing_frames_carry_the_token_counts() {
        let usage = Usage { prompt_tokens: 11, completion_tokens: 7 };
        let delta = frames(Wire::Anthropic, &Wire::Anthropic.end("m", usage))
            .into_iter()
            .find(|f| f["type"] == "message_delta")
            .unwrap();
        assert_eq!(delta["usage"], json!({ "input_tokens": 11, "output_tokens": 7 }));
        let start = frames(Wire::Anthropic, &Wire::Anthropic.start("m", 11)).remove(0);
        assert_eq!(start["message"]["usage"], json!({ "input_tokens": 11, "output_tokens": 0 }), "known by the first frame");
        for wire in [Wire::OllamaChat, Wire::OllamaGenerate] {
            let done = frames(wire, &wire.end("m", usage)).pop().unwrap();
            assert_eq!((done["prompt_eval_count"].as_u64(), done["eval_count"].as_u64()), (Some(11), Some(7)), "{wire:?}");
        }
    }

    #[test]
    fn a_failed_generation_ends_with_the_apis_error_shape() {
        for wire in WIRES {
            let body = wire.error("boom");
            let f = frames(wire, &body);
            assert!(f.iter().any(|x| x.to_string().contains("boom")), "{wire:?}");
            if matches!(wire, Wire::OpenAiChat | Wire::OpenAiCompletion) {
                assert_eq!(f[0], json!({ "error": { "message": "boom", "type": "server_error" } }));
                assert!(body.ends_with("data: [DONE]\n\n"));
            }
        }
    }
}
