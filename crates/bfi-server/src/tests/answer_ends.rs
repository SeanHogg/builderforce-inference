//! How an answer ends, in each dialect: at the length asked for or the end of the context
//! (`length`), or on its own (`stop`); and what the sampler's seed does to it.

use bfi_gguf::MetaValue;
use serde_json::Value;

use super::toy_model::{byte_level_letters, serve, strings, CTX};
use super::*;
use crate::engine_port::scripted::Scripted;
use crate::streaming::wire::tests::{frames, text_of};
use crate::streaming::{OllamaApi, Wire};
use crate::test_support::{post, serving_engine};

/// One route: how it takes a prompt and a length, and where it says why the answer ended.
struct Route {
    wire: Wire,
    uri: &'static str,
    prompt: fn(&str) -> String,
    /// The option of the longest answer, then the rest of the request.
    options: fn(u32, &str) -> String,
    /// Where the finish reason is: in the whole body, in the last frame that has one.
    whole: &'static str,
    streamed: &'static str,
    /// Its words for "stopped on its own" and "ran out of length".
    words: [&'static str; 2],
}

fn messages(prompt: &str) -> String {
    format!(r#""messages":[{{"role":"user","content":"{prompt}"}}]"#)
}

fn raw(prompt: &str) -> String {
    format!(r#""prompt":"{prompt}""#)
}

fn max_tokens(n: u32, more: &str) -> String {
    format!(r#""max_tokens":{n}{more}"#)
}

fn num_predict(n: u32, more: &str) -> String {
    format!(r#""options":{{"num_predict":{n}{more}}}"#)
}

const CHOICE: &str = "/choices/0/finish_reason";

const ROUTES: [Route; 5] = [
    Route {
        wire: Wire::OpenAiChat,
        uri: "/v1/chat/completions",
        prompt: messages,
        options: max_tokens,
        whole: CHOICE,
        streamed: CHOICE,
        words: ["stop", "length"],
    },
    Route {
        wire: Wire::OpenAiCompletion,
        uri: "/v1/completions",
        prompt: raw,
        options: max_tokens,
        whole: CHOICE,
        streamed: CHOICE,
        words: ["stop", "length"],
    },
    Route {
        wire: Wire::Anthropic,
        uri: "/v1/messages",
        prompt: messages,
        options: max_tokens,
        whole: "/stop_reason",
        streamed: "/delta/stop_reason",
        words: ["end_turn", "max_tokens"],
    },
    Route {
        wire: Wire::Ollama(OllamaApi::Chat),
        uri: "/api/chat",
        prompt: messages,
        options: num_predict,
        whole: "/done_reason",
        streamed: "/done_reason",
        words: ["stop", "length"],
    },
    Route {
        wire: Wire::Ollama(OllamaApi::Generate),
        uri: "/api/generate",
        prompt: raw,
        options: num_predict,
        whole: "/done_reason",
        streamed: "/done_reason",
        words: ["stop", "length"],
    },
];

impl Route {
    /// The finish reason of a request, and its answer's frames (one, the body, when it is
    /// not streamed).
    async fn ask(&self, state: &AppState, prompt: &str, n: u32, more: &str, stream: bool) -> (String, Vec<Value>) {
        let body = format!("{{{},{},\"stream\":{stream}}}", (self.prompt)(prompt), (self.options)(n, more));
        let (status, text) = post(state, self.uri, &body).await;
        assert_eq!(status, StatusCode::OK, "{} {body}: {text}", self.uri);
        let (got, at) = if stream { (frames(self.wire, &text), self.streamed) } else { (vec![serde_json::from_str(&text).unwrap()], self.whole) };
        let reason = got.iter().rev().find_map(|f| f.pointer(at)?.as_str());
        (reason.unwrap_or_else(|| panic!("{}: no finish reason in {text}", self.uri)).to_string(), got)
    }

    /// The text of an answer [`Self::ask`] gave.
    fn text(&self, got: &[Value], stream: bool) -> String {
        if stream {
            return text_of(self.wire, got);
        }
        let texts = ["/choices/0/message/content", "/choices/0/text", "/content/0/text", "/message/content", "/response"];
        texts.iter().find_map(|at| got[0].pointer(at)?.as_str()).unwrap().to_string()
    }
}

/// The toy's byte-level vocabulary, and after it the end marker a chat model says; its
/// end-of-text token is `eos`. With none it has no end marker either, which ends an answer by
/// its text, and goes on until something stops it.
fn toy(eos: Option<u32>) -> (AppState, tempfile::TempDir) {
    let last = if eos.is_some() { "<|im_end|>" } else { "ok" };
    let tokens = [byte_level_letters(), vec![last.into()]].concat();
    let mut keys = vec![("model", MetaValue::String("gpt2".into())), ("tokens", strings(tokens))];
    keys.extend(eos.map(|id| ("eos_token_id", MetaValue::U32(id))));
    serve(&keys)
}

#[tokio::test]
async fn regression_an_answer_that_reaches_the_end_of_the_context_ends_there_with_length() {
    // regression: a prompt that fits and a `max_tokens` past the context was decoded until
    // the KV cache refused a token: HTTP 500 "KV overflow", or a stream cut by an error.
    let (state, _dir) = toy(None);
    for route in &ROUTES {
        for stream in [false, true] {
            // Far past the context, and by one token.
            for n in [1_000, CTX as u32] {
                let (reason, _) = route.ask(&state, "hi", n, "", stream).await;
                assert_eq!(reason, route.words[1], "{} stream {stream}", route.uri);
            }
        }
    }
    let count = |v: &Value, at: &str| v.pointer(at).and_then(Value::as_u64).unwrap();
    let (_, body) = ROUTES[1].ask(&state, "hi", 1_000, "", false).await;
    assert_eq!(count(&body[0], "/usage/prompt_tokens"), 2);
    assert_eq!(count(&body[0], "/usage/completion_tokens"), CTX as u64 - 2, "the whole context is used");
}

#[tokio::test]
async fn regression_an_answer_cut_at_max_tokens_says_length_and_one_that_ends_says_stop() {
    // regression: every answer said it had stopped on its own, one cut at `max_tokens` too.
    let (state, _dir) = toy(None);
    let done = serving_engine(Scripted::saying(&["all", " said"], 3));
    for route in &ROUTES {
        for stream in [false, true] {
            assert_eq!(route.ask(&state, "hi", 3, "", stream).await.0, route.words[1], "{} stream {stream}", route.uri);
            assert_eq!(route.ask(&done, "hi", 3, "", stream).await.0, route.words[0], "{} stream {stream}", route.uri);
        }
    }
    // The real engine, made to say its end-of-text token.
    let (state, _dir) = toy(Some(5));
    let end = r#","grammar":"root ::= id(5)""#;
    assert_eq!(ROUTES[0].ask(&state, "hi", 3, end, false).await.0, "stop");
}

/// The id of [`toy`]'s end marker.
const IM_END: u32 = 96;

#[tokio::test]
async fn regression_a_constrained_answer_stops_where_it_is_complete() {
    // regression: `hi!!!!!!!!!!` up to `max_tokens`, with `length`.
    let chat = &ROUTES[0];
    let (state, _dir) = toy(Some(IM_END));
    for stream in [false, true] {
        for (n, says, why) in [(12, "hi", "stop"), (2, "hi", "stop"), (1, "h", "length")] {
            let (reason, got) = chat.ask(&state, "hi", n, r#","grammar":"root ::= \"hi\"""#, stream).await;
            assert_eq!((chat.text(&got, stream).as_str(), reason.as_str()), (says, why), "stream {stream}");
        }
    }
}

#[tokio::test]
async fn regression_a_grammar_that_may_stop_or_continue_does_either() {
    // The model prefers one of two letters: it stops where that one is its end token, and
    // goes on where the other is.
    let id = |letter: char| letter as u32 - '!' as u32;
    for stream in [false, true] {
        let mut answers = Vec::new();
        for (says, ends) in [('a', 'b'), ('b', 'a')] {
            let (state, _dir) = toy(Some(id(ends)));
            let more = r#","grammar":"root ::= id(64) | id(65)","temperature":0"#;
            let (reason, got) = ROUTES[0].ask(&state, "hi", 1, more, stream).await;
            let text = ROUTES[0].text(&got, stream);
            assert_eq!(text, if reason == "length" { says.to_string() } else { String::new() }, "{reason}");
            answers.push(reason);
        }
        answers.sort();
        assert_eq!(answers, ["length", "stop"]);
    }
}

#[tokio::test]
async fn regression_a_constraint_no_token_satisfies_is_a_400() {
    let (state, _dir) = toy(Some(IM_END));
    for stream in [false, true] {
        let body = format!(r#"{{{},"grammar":"root ::= \"é\"","stream":{stream}}}"#, messages("hi"));
        let (status, text) = post(&state, ROUTES[0].uri, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert!(text.contains("constraint_unsatisfiable"), "{text}");
    }
}

#[tokio::test]
async fn regression_a_seed_repeats_an_answer_and_requests_without_one_share_no_draws() {
    let (state, _dir) = toy(None);
    for route in &ROUTES {
        for stream in [false, true] {
            // Hot, so that the toy's few logits do not decide the answer.
            let answer = async |more: &str| {
                let (_, got) = route.ask(&state, "hi", 30, &format!(r#","temperature":5{more}"#), stream).await;
                route.text(&got, stream)
            };
            assert_ne!(answer("").await, answer("").await, "{} stream {stream}", route.uri);
            // The Messages API has no seed.
            if route.wire != Wire::Anthropic {
                let first = answer(r#","seed":1"#).await;
                assert_eq!(answer(r#","seed":1"#).await, first, "{} stream {stream}", route.uri);
                assert_ne!(answer(r#","seed":2"#).await, first, "{} stream {stream}", route.uri);
            }
        }
    }
}

#[tokio::test]
async fn regression_a_json_answer_stops_at_its_closing_brace() {
    // regression: `{}`, then blanks up to `max_tokens`, with `length`.
    let chat = &ROUTES[0];
    let (state, _dir) = toy(Some(IM_END));
    for stream in [false, true] {
        let mut reasons = std::collections::HashSet::new();
        for seed in 0..40 {
            let more = format!(r#","response_format":{{"type":"json_object"}},"temperature":5,"seed":{seed}"#);
            let (reason, got) = chat.ask(&state, "hi", 40, &more, stream).await;
            let text = chat.text(&got, stream);
            assert!(!text.contains("im_end"), "{text}");
            assert!(if reason == "stop" { text.ends_with(['}', ']']) } else { text.len() == 40 }, "{reason}: {text}");
            reasons.insert(reason);
        }
        assert_eq!(reasons.len(), 2, "some close within 40 tokens and some do not: {reasons:?}");
    }
}

#[tokio::test]
async fn regression_a_seed_no_generator_takes_is_a_400_that_says_so() {
    // regression: `1.0` was accepted, then refused; what is out of range got a parser's text.
    let (state, _dir) = toy(None);
    for route in ROUTES.iter().filter(|r| r.wire != Wire::Anthropic) {
        for (seed, want) in [("1.0", 200), ("-1", 200), ("1.5", 400), ("1e30", 400), ("true", 400)] {
            let body = format!("{{{},{},\"stream\":false}}", (route.prompt)("hi"), (route.options)(2, &format!(r#","seed":{seed}"#)));
            let (status, text) = post(&state, route.uri, &body).await;
            assert_eq!(status.as_u16(), want, "{} {seed}: {text}", route.uri);
            assert!(want == 200 || text.contains("seed must be an integer"), "{text}");
        }
    }
}
