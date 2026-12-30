//! Calls in the tags DeepSeek and GLM write them in, whole, malformed and as they arrive. The
//! texts are what the chat templates of these models write for a call they are given.

use super::*;
use crate::openai::stream_text::StreamText;
use crate::openai::{ChatRequest, ChatTurn};
use crate::test_work::{byte_tokenizer, cut, Gen};

const GLM_45: &str = "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a b.rs</arg_value>\n<arg_key>lines</arg_key>\n<arg_value>[1, 2]</arg_value>\n</tool_call>";
const GLM_47: &str = "<tool_call>read<arg_key>path</arg_key><arg_value>a b.rs</arg_value><arg_key>lines</arg_key><arg_value>[1, 2]</arg_value></tool_call>";
const DEEPSEEK_V31: &str = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read<｜tool▁sep｜>{\"path\": \"a b.rs\", \"lines\": [1, 2]}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
const DEEPSEEK_R1: &str = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read\n```json\n{\"path\": \"a b.rs\", \"lines\": [1, 2]}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

/// The tools of the requests here, as a client sends them.
fn specs() -> Value {
    let tool = |name: &str, properties: Value| json!({ "name": name, "input_schema": { "type": "object", "properties": properties } });
    json!([
        tool("read", json!({ "path": { "type": "string" }, "lines": { "type": "array" } })),
        tool("write", json!({ "content": { "type": "string" }, "mode": { "type": "integer" } })),
        tool("add", json!({ "who": { "type": "object" } })),
        tool("f", json!({ "a": { "type": "integer" } })),
        tool("g", json!({})),
        tool("list", json!({})),
    ])
}

fn offered() -> OfferedTools {
    OfferedTools::new(&parse_tool_specs(&specs()).unwrap())
}

/// The name and arguments of each call in `text`.
fn calls(text: &str) -> Vec<(String, String)> {
    let calls = parse_tool_calls(text, &offered()).unwrap_or_default();
    for (number, call) in calls.iter().enumerate() {
        assert_eq!(call.id, format!("call_bfi_{number}"));
    }
    calls.into_iter().map(|call| (call.name, call.arguments)).collect()
}

fn one(name: &str, arguments: &str) -> Vec<(String, String)> {
    vec![(name.to_string(), arguments.to_string())]
}

/// Whether a reply arriving as `tokens` is a call before it ends or at its end. The watch and
/// the parser agree after every token.
fn watched(tokens: &[Vec<u8>]) -> Option<Vec<ParsedToolCall>> {
    let (tok, tools) = (byte_tokenizer(tokens), offered());
    let (mut reply, mut watch) = (StreamText::default(), ToolCallWatch::default());
    let mut bytes = Vec::new();
    for (id, token) in tokens.iter().enumerate() {
        bytes.extend_from_slice(token);
        let from = reply.push(&tok, id as u32);
        let calls = watch.poll(&reply, from, &tools);
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(calls, parse_tool_calls(&text, &tools), "{text:?} after token {id}");
        if calls.is_some() {
            return calls;
        }
    }
    None
}

/// `block` is the one call given, and nothing before its last byte is a call: of the parser,
/// and of the watch with every byte as a token.
fn assert_call_only_when_whole(block: &str, name: &str, arguments: &str) {
    let tools = offered();
    for (end, _) in block.char_indices() {
        assert_eq!(parse_tool_calls(&block[..end], &tools), None, "{}", &block[..end]);
    }
    assert_eq!(calls(block), one(name, arguments), "{block}");
    let bytes: Vec<Vec<u8>> = block.bytes().map(|byte| vec![byte]).collect();
    assert_eq!(watched(&bytes), parse_tool_calls(block, &tools), "{block}");
}

#[test]
fn regression_a_call_in_the_model_s_own_tags_is_read() {
    // regression: only JSON was read, so GLM's call was plain text, and DeepSeek's was none
    // or, with an argument called `name`, a call of that argument's value.
    for text in [GLM_45, GLM_47] {
        assert_eq!(calls(text), one("read", r#"{"lines":[1,2],"path":"a b.rs"}"#), "{text}");
    }
    // DeepSeek's arguments are JSON already, and stay as they were written.
    for text in [DEEPSEEK_V31, DEEPSEEK_R1] {
        assert_eq!(calls(text), one("read", r#"{"path": "a b.rs", "lines": [1, 2]}"#), "{text}");
    }
}

#[test]
fn a_call_is_read_after_the_thinking_and_the_prose() {
    let thinking = "<think>The map {\"name\": \"x\"} is not it: if (a) { b }</think>\n\nReading.\n";
    for text in [GLM_45, GLM_47, DEEPSEEK_V31, DEEPSEEK_R1] {
        assert_eq!(calls(&format!("{thinking}{text}")), calls(text), "{text}");
    }
}

#[test]
fn a_call_without_arguments_has_an_empty_object() {
    for text in [
        "<tool_call>list</tool_call>",
        "<tool_call>\nlist\n</tool_call>",
        "<｜tool▁call▁begin｜>list<｜tool▁sep｜>{}<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>list<｜tool▁sep｜><｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>list\n```json\n{}\n```<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>list<｜tool▁call▁end｜>",
    ] {
        assert_eq!(calls(text), one("list", "{}"), "{text}");
    }
}

#[test]
fn every_block_of_a_reply_is_a_call() {
    let both = |arguments: [&str; 2]| [one("f", arguments[0]), one("g", arguments[1])].concat();
    let glm = "<tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>\n<tool_call>g</tool_call>";
    assert_eq!(calls(glm), both(["{\"a\":1}", "{}"]));
    let deepseek = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>f<｜tool▁sep｜>{\"a\":1}<｜tool▁call▁end｜>\
                    <｜tool▁call▁begin｜>g<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    assert_eq!(calls(deepseek), both(["{\"a\":1}", "{}"]));
}

#[test]
fn a_block_of_the_other_kind_in_an_argument_is_text() {
    let inner = "<tool_call>g</tool_call>";
    let text = format!("<｜tool▁call▁begin｜>write<｜tool▁sep｜>{{\"text\":\"{inner}\"}}<｜tool▁call▁end｜>");
    assert_eq!(calls(&text), one("write", &format!("{{\"text\":\"{inner}\"}}")));
}

#[test]
fn what_is_no_call_stays_text() {
    for text in [
        // Prose, or JSON that is no call.
        "<tool_call>call the tool</tool_call>",
        "<tool_call></tool_call>",
        "<tool_call>1</tool_call>",
        "<tool_call>{\"x\":1}</tool_call>",
        // A key without its value, and a value without its end.
        "<tool_call>f<arg_key>a</arg_key></tool_call>",
        "<tool_call>f<arg_key>a</arg_key><arg_value>1</tool_call>",
        "<tool_call>f<arg_key>a</arg_key>1</tool_call>",
        // No separator, no name, and arguments that are not an object.
        "<｜tool▁call▁begin｜>f{}<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜><｜tool▁sep｜>{}<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>f<｜tool▁sep｜>{\"a\":<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n[1]\n```<｜tool▁call▁end｜>",
    ] {
        assert_eq!(parse_tool_calls(text, &offered()), None, "{text}");
    }
}

#[test]
fn regression_an_argument_that_looks_like_a_call_is_none() {
    // regression: `{"name":"Bob"}` was the first object of the reply, so it was a call of
    // `Bob`, and the reply ended there, before its block did.
    let object = "{\"name\":\"Bob\"}";
    let blocks = [
        format!("<tool_call>add<arg_key>who</arg_key><arg_value>{object}</arg_value></tool_call>"),
        format!("<｜tool▁call▁begin｜>add<｜tool▁sep｜>{{\"who\":{object}}}<｜tool▁call▁end｜>"),
        format!("<｜tool▁call▁begin｜>function<｜tool▁sep｜>add\n```json\n{{\"who\":{object}}}\n```<｜tool▁call▁end｜>"),
    ];
    for block in &blocks {
        assert_call_only_when_whole(block, "add", &format!("{{\"who\":{object}}}"));
    }
    let direct = format!("<｜tool▁call▁begin｜>add<｜tool▁sep｜>{object}");
    assert_eq!(parse_tool_calls(&direct, &offered()), None);
    // After a block has ended, and before its arguments, an object is what it was.
    assert_eq!(calls(&format!("<tool_call>1</tool_call>{object}")), one("Bob", "{}"));
    assert_eq!(calls(&format!("<tool_call>\n{object}")), one("Bob", "{}"));
}

/// GLM's call of `write` with `content` as the model writes it, and the arguments that are it.
fn writes(content: &str) -> (String, String) {
    let block = format!("<tool_call>write<arg_key>content</arg_key><arg_value>{content}</arg_value></tool_call>");
    (block, json!({ "content": content }).to_string())
}

#[test]
fn regression_a_string_argument_stays_as_the_model_wrote_it() {
    // regression: a file of JSON arrived as an object with its keys in another order, and `5`
    // as a number, though the tool takes a string.
    for content in ["{\"b\":1,\"a\":2}", "5", "true", "null", "\"q\"", " x\n", ""] {
        let (block, arguments) = writes(content);
        assert_call_only_when_whole(&block, "write", &arguments);
    }
    let mode = "<tool_call>write<arg_key>mode</arg_key><arg_value>5</arg_value></tool_call>";
    assert_call_only_when_whole(mode, "write", "{\"mode\":5}");
}

#[test]
fn regression_tags_inside_an_argument_are_part_of_it() {
    // regression: an opening tag in a value hid the block around it, so JSON in the value ran
    // as a call; a closing tag in a value cut the block.
    for content in [
        "<tool_call>",
        "</tool_call>",
        "<tool_call>{\"name\":\"Bob\"}",
        "<tool_call>{\"name\":\"Bob\"}</tool_call>",
        "Write <tool_call>list</tool_call> to call it: {\"name\":\"Bob\"}",
        "</tool_call>{\"name\":\"Bob\"}",
        "<｜tool▁call▁begin｜>list<｜tool▁sep｜>{}<｜tool▁call▁end｜>",
    ] {
        let (block, arguments) = writes(content);
        assert_call_only_when_whole(&block, "write", &arguments);
    }
}

#[test]
fn regression_a_tag_in_prose_is_a_call_only_of_a_tool_the_request_has() {
    // regression: one word between the tags was a call, for every model.
    let prose = [
        "Wrap it in <tool_call>word</tool_call> tags.",
        "<｜tool▁call▁begin｜>word<｜tool▁sep｜>{}<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>word\n```json\n{}\n```<｜tool▁call▁end｜>",
    ];
    for text in prose {
        let tokens: Vec<Vec<u8>> = text.bytes().map(|byte| vec![byte]).collect();
        assert_eq!(watched(&tokens), None, "{text}");
        // The call after it is found.
        assert_call_only_when_whole(&format!("{text}\n{GLM_47}"), "read", r#"{"lines":[1,2],"path":"a b.rs"}"#);
    }
    // Without tools of that name, JSON is a call as it always was.
    assert_eq!(calls("<tool_call>{\"name\":\"word\"}</tool_call>"), one("word", "{}"));
}

#[test]
fn regression_an_unclosed_key_in_prose_does_not_hide_the_call_after_it() {
    // regression: the key went on to the first `</arg_key>`, which is the real call's.
    let call = "<tool_call>read<arg_key>path</arg_key><arg_value>x <b> </arg_value></tool_call>";
    let arguments = "{\"path\":\"x <b> \"}";
    for prose in ["Format: <tool_call>name<arg_key>.\n", "<tool_call>read<arg_key>path</arg_\n", "<tool_call>read<arg_key>path<arg_value>"] {
        assert_call_only_when_whole(&format!("{prose}{call}"), "read", arguments);
    }
    // Each of many such blocks is read once: read to the end of the text, this would not end.
    let many = "<tool_call>name<arg_key>".repeat(50_000);
    assert_eq!(calls(&format!("{many}{call}")), one("read", arguments));
}

#[test]
fn regression_a_turn_reads_arguments_by_the_schemas_of_its_request() {
    let request = json!({ "messages": [{ "role": "user", "content": "hi" }], "tools": specs() });
    let plan = ChatRequest::from_json(&request.to_string()).unwrap().plan("{{ messages[0].content }}").unwrap();
    let content = "{\"b\":1,\"a\":\"</tool_call>\"}";
    let reply = format!(
        "<tool_call>write<arg_key>content</arg_key><arg_value>{content}</arg_value><arg_key>mode</arg_key><arg_value>5</arg_value></tool_call>"
    );
    let tokens: Vec<Vec<u8>> = reply.as_bytes().chunks(3).map(<[u8]>::to_vec).collect();
    let tok = byte_tokenizer(&tokens);
    let mut turn = ChatTurn::new(&plan, &[0], 4096, "c".into(), 0).unwrap();
    for id in 0..tokens.len() {
        assert!(turn.finish().is_none(), "ended before token {id}");
        turn.accept_token(id as u32, &tok);
    }
    let done: Value = serde_json::from_str(&turn.completion_json()).unwrap();
    let choice = &done["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{done}");
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "write");
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({ "content": content, "mode": 5 }));
}

/// Parts of the new formats, whole and cut, with tags inside values.
const FRAGMENTS: &[&str] = &[
    "<tool_call>", "</tool_call>", "f", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<arg_key>a</arg_key>", "<arg_value>1</arg_value>",
    "<arg_value>{\"name\":\"x\"}</arg_value>", "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜tool▁sep｜>", "<｜tool▁call▁end｜>", "<｜tool▁", "call▁end｜>",
    "function<｜tool▁sep｜>", "f<｜tool▁sep｜>{\"name\":\"x\"}", "\n```json\n{\"a\":1}\n```", "{\"name\":\"f\"}", "{", "}", "[", "]", "```", "\n", " ", ">", "<", "｜", "a b",
    "<tool_call>f</tool_call>", "<｜tool▁call▁begin｜>f<｜tool▁sep｜>{}<｜tool▁call▁end｜>", "\u{3000}",
    "<tool_call>f<arg_key>", "<tool_call>f<arg_key>a</arg_key><arg_value>", "</arg_value></tool_call>", "<arg_value><tool_call></arg_value>", "<arg_value></tool_call></arg_value>",
    "<arg_value><tool_call>{\"name\":\"x\"}</tool_call></arg_value>", "<arg_value>\"<｜tool▁call▁begin｜>\"</arg_value>", "<tool_call>word</tool_call>",
    "<｜tool▁call▁begin｜>f<｜tool▁sep｜>{\"a\":\"<tool_call>g</tool_call><｜tool▁call▁end｜>\"}",
];

#[test]
fn the_watch_finds_these_calls_at_the_token_that_completes_them() {
    let mut g = Gen::new(0x7002);
    let (mut found, mut none) = (0, 0);
    let (nested, _) = writes("<tool_call>{\"name\":\"x\"}</tool_call>");
    let whole = [GLM_45, GLM_47, DEEPSEEK_V31, DEEPSEEK_R1, &nested];
    for round in 0..6_000 {
        let text: String = match whole.get(round / 25) {
            Some(text) => format!("Reading.\n{text}"),
            None => (0..g.below(9) + 1).map(|_| *g.pick(FRAGMENTS)).collect(),
        };
        let longest = *g.pick(&[1, 3, 8, 40]);
        if watched(&cut(&mut g, text.as_bytes(), longest)).is_some() { found += 1 } else { none += 1 }
    }
    assert!(found > 300 && none > 300, "both outcomes covered: {found} / {none}");
}
