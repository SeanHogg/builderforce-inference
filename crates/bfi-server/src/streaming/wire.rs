//! The frames of each streaming API: OpenAI chat / completion SSE, Anthropic Messages
//! events, Ollama NDJSON; and the pieces the whole (non-streamed) bodies share with them.

#[cfg(test)]
mod folded_tests;
mod timings;

use bfi_runtime::openai::{chunk_value, mark_folded, usage_value, Finish};
use serde_json::{json, Value};

pub(crate) use self::timings::Timings;
use crate::handlers::now_secs;

/// The frame format of one streaming API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAiChat,
    OpenAiCompletion,
    Anthropic,
    Ollama(OllamaApi),
}

/// Which Ollama route: its objects carry the text in different fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OllamaApi {
    Chat,
    Generate,
}

/// Token counts of a finished generation, for the closing frames and the usage fields, how
/// it ended, its serve timings when the engine timed it, and whether its prompt was folded.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish: Finish,
    pub timings: Option<Timings>,
    /// [`bfi_runtime::ChatPrompt::folded`].
    pub prompt_folded: bool,
}

impl Usage {
    /// Token counts with no timings (an untimed generation, or a frame sent before the end).
    pub(crate) fn counts(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self { prompt_tokens, completion_tokens, ..Self::default() }
    }

    /// Anthropic's `stop_reason` for how the generation ended.
    pub(crate) fn stop_reason(self) -> &'static str {
        match self.finish {
            Finish::Stop => "end_turn",
            Finish::Length => "max_tokens",
            Finish::ToolCalls => "tool_use",
        }
    }

    /// Put what goes beside `body`'s `usage` on it: the `timings` object when there are
    /// timings, and `prompt_folded` when the prompt was folded.
    pub(crate) fn attach_extras(self, body: &mut Value) {
        if let Some(t) = self.timings {
            body["timings"] = t.json();
        }
        mark_folded(body, self.prompt_folded);
    }

    /// `body` with its extras (see [`Usage::attach_extras`]).
    pub(crate) fn with_extras(self, mut body: Value) -> Value {
        self.attach_extras(&mut body);
        body
    }

    /// OpenAI's `usage` object.
    pub(crate) fn openai(self) -> Value {
        usage_value(self.prompt_tokens, self.completion_tokens)
    }

    /// OpenAI's `usage` object for a request that only reads (embeddings).
    pub(crate) fn openai_prompt_only(self) -> Value {
        json!({ "prompt_tokens": self.prompt_tokens, "total_tokens": self.prompt_tokens })
    }

    /// Anthropic's `usage` object.
    pub(crate) fn anthropic(self) -> Value {
        json!({ "input_tokens": self.prompt_tokens, "output_tokens": self.completion_tokens })
    }
}

impl Wire {
    pub(crate) fn content_type(self) -> &'static str {
        match self {
            Wire::Ollama(_) => "application/x-ndjson",
            _ => "text/event-stream",
        }
    }

    /// Frames before the first text. `prompt_tokens` is the processed prompt's length,
    /// where the API reports it up front (Anthropic `message_start.usage`).
    pub(crate) fn start(self, model: &str, prompt_tokens: usize) -> String {
        match self {
            Wire::OpenAiChat => sse(&chat_chunk(model, json!({ "role": "assistant" }), None)),
            Wire::Anthropic => format!(
                "{}{}",
                anthropic_message_start(model, prompt_tokens),
                content_block_start(0, &json!({ "type": "text", "text": "" }))
            ),
            Wire::OpenAiCompletion | Wire::Ollama(_) => String::new(),
        }
    }

    /// One piece of generated text.
    pub(crate) fn text(self, model: &str, text: &str) -> String {
        match self {
            Wire::OpenAiChat => sse(&chat_chunk(model, json!({ "content": text }), None)),
            Wire::OpenAiCompletion => sse(&completion_envelope(model, text, None, None)),
            Wire::Anthropic => event(
                "content_block_delta",
                &json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
            ),
            Wire::Ollama(api) => ndjson(&ollama_body(api, model, text, None)),
        }
    }

    /// Frames after the last text: how the generation ended, its token counts where the API
    /// reports them (Anthropic `message_delta.usage`, Ollama's `done` line) and its
    /// timings (`timings` on the final OpenAI chunk and the Anthropic `message_delta`,
    /// Ollama's duration fields on its `done` line).
    pub(crate) fn end(self, model: &str, usage: Usage) -> String {
        let finish = Some(usage.finish.as_str());
        match self {
            Wire::OpenAiChat => format!("{}{}", sse(&usage.with_extras(chat_chunk(model, json!({}), finish))), sse_done()),
            Wire::OpenAiCompletion => {
                format!("{}{}", sse(&usage.with_extras(completion_envelope(model, "", finish, None))), sse_done())
            }
            Wire::Anthropic => format!("{}{}", content_block_stop(0), anthropic_message_end(usage.stop_reason(), usage)),
            Wire::Ollama(api) => ndjson(&ollama_body(api, model, "", Some(usage))),
        }
    }

    /// A whole stream at once: start, the finished text, end. A request whose text is
    /// only known at the end (tools enabled, no tool call) streams this same shape.
    pub(crate) fn whole(self, model: &str, text: &str, usage: Usage) -> String {
        let piece = if text.is_empty() { String::new() } else { self.text(model, text) };
        format!("{}{piece}{}", self.start(model, usage.prompt_tokens), self.end(model, usage))
    }

    /// A generation that failed after the stream started (the status is already sent),
    /// in each API's error shape.
    pub(crate) fn error(self, msg: &str) -> String {
        match self {
            Wire::Anthropic => event("error", &json!({ "type": "error", "error": { "type": "api_error", "message": msg } })),
            Wire::Ollama(_) => ndjson(&json!({ "error": msg })),
            Wire::OpenAiChat | Wire::OpenAiCompletion => {
                format!("{}{}", sse(&json!({ "error": { "message": msg, "type": "server_error" } })), sse_done())
            }
        }
    }
}

/// The id and creation time every OpenAI chat object carries.
pub(crate) fn chat_id_created() -> (&'static str, u64) {
    ("chatcmpl-bfi", now_secs())
}

/// An OpenAI chat stream chunk.
pub(crate) fn chat_chunk(model: &str, delta: Value, finish: Option<&str>) -> Value {
    let (id, created) = chat_id_created();
    chunk_value(id, created, model, delta, finish)
}

/// An OpenAI text-completion object: a streamed chunk (`usage` None) or the whole
/// response (with its finish reason and token counts).
pub(crate) fn completion_envelope(model: &str, text: &str, finish: Option<&str>, usage: Option<Usage>) -> Value {
    let mut v = json!({
        "id": "cmpl-bfi",
        "object": "text_completion",
        "created": now_secs(),
        "model": model,
        "choices": [{ "index": 0, "text": text, "finish_reason": finish }]
    });
    if let Some(u) = usage {
        v["usage"] = u.openai();
        u.attach_extras(&mut v);
    }
    v
}

/// An Ollama chat / generate object: a streamed piece (`usage` None, `done: false`) or the
/// final one (`done: true` with its reason and the token counts) — a whole response is the final one
/// carrying all of the text.
pub(crate) fn ollama_body(api: OllamaApi, model: &str, text: &str, usage: Option<Usage>) -> Value {
    let mut v = match api {
        OllamaApi::Chat => json!({ "model": model, "message": { "role": "assistant", "content": text } }),
        OllamaApi::Generate => json!({ "model": model, "response": text }),
    };
    v["done"] = json!(usage.is_some());
    if let Some(u) = usage {
        v["done_reason"] = json!(u.finish.as_str());
        v["prompt_eval_count"] = json!(u.prompt_tokens);
        v["eval_count"] = json!(u.completion_tokens);
        mark_folded(&mut v, u.prompt_folded);
        if let Some(t) = u.timings {
            t.ollama_into(&mut v);
        }
    }
    v
}

/// An Anthropic `message` object: the whole non-streamed answer (with its extras
/// beside `usage`), or (no content, no stop reason yet) the one `message_start` carries.
pub(crate) fn anthropic_envelope(model: &str, content: Value, stop_reason: Option<&str>, usage: Usage) -> Value {
    usage.with_extras(json!({
        "id": "msg_bfi", "type": "message", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "usage": usage.anthropic()
    }))
}

/// The Anthropic `message_start` event, shared by text and tool-use streams. It carries
/// no timings: they are known at the end (`message_delta`).
pub(crate) fn anthropic_message_start(model: &str, input_tokens: usize) -> String {
    let usage = Usage::counts(input_tokens, 0);
    event("message_start", &json!({ "type": "message_start", "message": anthropic_envelope(model, json!([]), None, usage) }))
}

/// The Anthropic `content_block_start` event for block `index`.
pub(crate) fn content_block_start(index: usize, block: &Value) -> String {
    event("content_block_start", &json!({ "type": "content_block_start", "index": index, "content_block": block }))
}

/// The Anthropic `content_block_stop` event for block `index`.
pub(crate) fn content_block_stop(index: usize) -> String {
    event("content_block_stop", &json!({ "type": "content_block_stop", "index": index }))
}

/// The Anthropic `message_delta` (stop reason, token counts) and `message_stop` events
/// that end every stream, text or tool use.
pub(crate) fn anthropic_message_end(stop_reason: &str, usage: Usage) -> String {
    let delta = usage.with_extras(json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason }, "usage": usage.anthropic() }));
    format!("{}{}", event("message_delta", &delta), event("message_stop", &json!({ "type": "message_stop" })))
}

pub(crate) fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}

/// The OpenAI stream terminator.
pub(crate) fn sse_done() -> &'static str {
    "data: [DONE]\n\n"
}

pub(crate) fn event(name: &str, v: &Value) -> String {
    format!("event: {name}\ndata: {v}\n\n")
}

pub(crate) fn ndjson(v: &Value) -> String {
    format!("{v}\n")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const OLLAMA: [OllamaApi; 2] = [OllamaApi::Chat, OllamaApi::Generate];
    pub(crate) const WIRES: [Wire; 5] =
        [Wire::OpenAiChat, Wire::OpenAiCompletion, Wire::Anthropic, Wire::Ollama(OLLAMA[0]), Wire::Ollama(OLLAMA[1])];

    /// Every frame of `body` parsed: SSE `data:` payloads, or NDJSON lines.
    pub(crate) fn frames(wire: Wire, body: &str) -> Vec<Value> {
        let lines = body.lines().filter(|l| !l.is_empty());
        match wire {
            Wire::Ollama(_) => lines.map(|l| serde_json::from_str(l).unwrap()).collect(),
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
                Wire::Ollama(OllamaApi::Chat) => f["message"]["content"].as_str().map(String::from),
                Wire::Ollama(OllamaApi::Generate) => f["response"].as_str().map(String::from),
            })
            .collect()
    }

    #[test]
    fn every_wire_frames_pieces_a_client_reassembles() {
        let usage = Usage::counts(11, 7);
        for wire in WIRES {
            // `start` takes the prompt length since 837e161 (Anthropic `message_start.usage`).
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
                Wire::Ollama(_) => {
                    assert_eq!(f.last().unwrap()["done"], true);
                    assert!(f[..f.len() - 1].iter().all(|x| x["done"] == false));
                }
            }
        }
    }

    #[test]
    fn closing_frames_carry_the_token_counts() {
        let usage = Usage::counts(11, 7);
        let delta = frames(Wire::Anthropic, &Wire::Anthropic.end("m", usage))
            .into_iter()
            .find(|f| f["type"] == "message_delta")
            .unwrap();
        assert_eq!(delta["usage"], json!({ "input_tokens": 11, "output_tokens": 7 }));
        for wire in OLLAMA.map(Wire::Ollama) {
            let done = frames(wire, &wire.end("m", usage)).pop().unwrap();
            assert_eq!((done["prompt_eval_count"].as_u64(), done["eval_count"].as_u64()), (Some(11), Some(7)), "{wire:?}");
        }
    }

    #[test]
    fn regression_message_start_carries_the_prompt_tokens() {
        let start = frames(Wire::Anthropic, &Wire::Anthropic.start("m", 11)).remove(0);
        assert_eq!(start["message"]["usage"], json!({ "input_tokens": 11, "output_tokens": 0 }));
        assert_eq!(start["message"], anthropic_envelope("m", json!([]), None, Usage::counts(11, 0)));
    }

    #[test]
    fn regression_an_ollama_whole_response_is_the_final_stream_object_with_all_the_text() {
        let usage = Usage::counts(4, 2);
        for api in OLLAMA {
            let wire = Wire::Ollama(api);
            let whole = ollama_body(api, "m", "hi there", Some(usage));
            assert_eq!(text_of(wire, std::slice::from_ref(&whole)), "hi there");
            let mut last = frames(wire, &wire.end("m", usage)).pop().unwrap();
            assert_eq!(text_of(wire, std::slice::from_ref(&last)), "");
            if api == OllamaApi::Chat {
                last["message"]["content"] = json!("hi there");
            } else {
                last["response"] = json!("hi there");
            }
            assert_eq!(whole, last, "{wire:?}");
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

    #[test]
    fn regression_a_completion_chunk_and_the_whole_completion_are_one_envelope() {
        let usage = Usage::counts(3, 1);
        let chunk = completion_envelope("m", "hi", None, None);
        let whole = completion_envelope("m", "hi", Some("stop"), Some(usage));
        for v in [&chunk, &whole] {
            assert_eq!((v["id"].as_str(), v["object"].as_str(), v["model"].as_str()), (Some("cmpl-bfi"), Some("text_completion"), Some("m")));
            assert!(v["created"].is_u64(), "{v}");
            assert_eq!(v["choices"][0]["text"], "hi");
        }
        assert!(chunk.get("usage").is_none() && chunk["choices"][0]["finish_reason"].is_null());
        assert_eq!((&whole["usage"], &whole["choices"][0]["finish_reason"]), (&usage.openai(), &json!("stop")));
        assert_eq!(Usage::counts(4, 0).openai_prompt_only(), json!({ "prompt_tokens": 4, "total_tokens": 4 }));
    }

    #[test]
    fn counts_are_token_counts_with_no_timings() {
        let u = Usage::counts(5, 3);
        assert_eq!((u.prompt_tokens, u.completion_tokens, u.timings), (5, 3, None));
        assert_eq!(Usage::counts(0, 0), Usage::default());
    }
}
