//! A chat template cannot run or write without end, and a real one is nowhere near the limits.

use serde_json::json;

use super::real_templates::BONSAI;
use super::*;
use crate::openai::ChatRequest;

/// Instructions, then bytes: each endless in practice, and quick to refuse.
const ENDLESS: [&str; 3] = [
    "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}",
    "{% macro m() %}{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}{% endmacro %}{{ m() }}",
    "{% for a in range(100000) %}{{ messages[0].content }}{% endfor %}",
];

#[test]
fn regression_a_template_that_does_not_end_is_a_typed_error() {
    // regression: nested ranges ran for 10 s and made 30 MB while the engine was held.
    let message = ChatMessage { role: "user".into(), content: "word ".repeat(1_000) };
    for source in ENDLESS {
        let refused = chat_prompt(source, std::slice::from_ref(&message)).unwrap_err();
        assert!(matches!(refused, PromptError::Template(_)), "{source}: {refused}");
        // On the OpenAI route too, where no other prompt is made instead.
        let request = json!({ "messages": [&message] }).to_string();
        let refused = ChatRequest::from_json(&request).unwrap().plan(source).unwrap_err();
        assert!(refused.starts_with("template_limit: "), "{source}: {refused}");
    }
}

#[test]
fn a_long_conversation_with_tools_takes_a_tenth_of_the_limits() {
    let tools: Vec<_> = (0..64)
        .map(|i| {
            let parameters = json!({ "type": "object", "properties": { "path": { "type": "string" }, "line": { "type": "integer" } } });
            json!({ "type": "function", "function": { "name": format!("tool_{i}"), "description": "Reads one file.", "parameters": parameters } })
        })
        .collect();
    let round = |i: usize| {
        let call = json!([{ "type": "function", "function": { "name": "tool_1", "arguments": { "path": format!("src/{i}.rs") } } }]);
        [
            json!({ "role": "user", "content": format!("Read file {i} and say what it does.") }),
            json!({ "role": "assistant", "content": "I will read it.", "tool_calls": call }),
            json!({ "role": "tool", "content": "fn main() { println!(\"one line of a file\"); }\n".repeat(8) }),
            json!({ "role": "assistant", "content": "It prints one line, eight times over." }),
        ]
    };
    // About 150 tokens a round: 256k tokens, the longest trained context a Qwen has.
    let rounds: Vec<_> = (0..1_700).flat_map(round).collect();
    let tenth = TemplateLimits { instructions: LIMITS.instructions / 10, bytes: LIMITS.bytes / 10 };
    let prompt = render_within(tenth, BONSAI.into(), Value::from_serialize(&rounds), Some(&json!(tools)), true).unwrap();
    assert!(prompt.len() > 750_000, "a prompt that fills the context: {} bytes", prompt.len());
}
