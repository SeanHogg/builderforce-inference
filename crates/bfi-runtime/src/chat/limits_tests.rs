//! A chat template cannot run or write without end, and a real one is nowhere near the limits.

use minijinja::Environment;
use serde_json::json;

use super::real_templates::BONSAI;
use super::*;
use crate::openai::ChatRequest;

/// Instructions, instructions inside a macro, then bytes: each endless in practice.
const ENDLESS: [&str; 3] = [
    "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}",
    "{% macro m() %}{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}{% endmacro %}{{ m() }}",
    WRITES,
];
const WRITES: &str = "{% for a in range(100000) %}{{ messages[0].content }}{% endfor %}";

#[test]
fn regression_a_template_that_does_not_end_is_a_typed_error() {
    // regression: nested ranges ran for 10 s and made 30 MB while the engine was held.
    let message = ChatMessage { role: "user".into(), content: "word ".repeat(1_000) };
    let messages = Value::from_serialize([&message]);
    // A hundredth of the limits: an unoptimised build is slow to run all the instructions.
    let small = TemplateLimits { instructions: LIMITS.instructions / 100, bytes: LIMITS.bytes / 100 };
    for source in ENDLESS {
        let refused = render_within(small, source.into(), messages.clone(), None, true).unwrap_err();
        assert!(matches!(refused.downcast_ref(), Some(PromptError::Template(_))), "{source}: {refused}");
    }
    // The routes that use the limits themselves, the OpenAI one too, where no other prompt
    // is made instead.
    let refused = chat_prompt(WRITES, std::slice::from_ref(&message)).unwrap_err();
    assert!(matches!(refused, PromptError::Template(_)), "{refused}");
    let request = json!({ "messages": [&message] }).to_string();
    let refused = ChatRequest::from_json(&request).unwrap().plan(WRITES).unwrap_err();
    assert!(refused.starts_with("template_limit: "), "{refused}");
}

/// Text that is built and not written, over the limits of the test that has them refused.
const BUILT: [&str; 7] = [
    "{% set ns = namespace(x='ab') %}{% for i in range(22) %}{% set y %}{{ ns.x }}{{ ns.x }}{% endset %}{% set ns.x = y %}{% endfor %}ok",
    "{% macro m() %}{% for i in range(4000) %}{{ messages[0].content }}{% endfor %}{% endmacro %}{% set y = m() %}ok",
    "{% set y %}{% for i in range(400) %}{{ [messages[0].content] * 10 }}{% endfor %}{% endset %}ok",
    "{% set ns = namespace(x='ab') %}{% for i in range(22) %}{% set ns.x = ns.x.replace('a', 'aa') %}{% endfor %}ok",
    "{% set ns = namespace(x='ab') %}{% for i in range(22) %}{% set ns.x = ns.x | replace('a', 'aa') %}{% endfor %}ok",
    "{% autoescape true %}{% set y %}{% for i in range(4000) %}{{ messages[0].content }}{% endfor %}{% endset %}{% endautoescape %}ok",
    "{% autoescape true %}{% set y = ('<' * 4000) | replace('&', messages[0].content | safe) %}{% endautoescape %}ok",
];

#[test]
fn regression_a_string_that_is_built_and_not_written_is_bounded() {
    // regression: only what was written counted.
    let messages = Value::from_serialize([ChatMessage { role: "user".into(), content: "word ".repeat(200) }]);
    let small = TemplateLimits { instructions: LIMITS.instructions, bytes: LIMITS.bytes / 100 };
    let kept: Vec<_> = BUILT
        .into_iter()
        .filter_map(|source| match render_within(small, source.into(), messages.clone(), None, true) {
            Ok(text) => Some(format!("{source}: {text}")),
            Err(e) => {
                assert!(matches!(e.downcast_ref(), Some(PromptError::Template(_))), "{source}: {e}");
                None
            }
        })
        .collect();
    assert!(kept.is_empty(), "not refused: {kept:#?}");
}

#[test]
fn values_are_written_as_minijinja_writes_them() {
    let source = "{{ missing }}|{{ none }}|{{ true }}|{{ 7 }}|{{ 1.0 }}|{{ 'é\n' }}|{{ [1, 'a', none] }}|{{ {'k': [2]} }}|\
        {{ {'k': '<'} | tojson }}|{{ 'aXbX' | replace('X', '<') }}|{{ 'ab' | replace('', '-') }}|\
        {% autoescape true %}{{ '<a & b>' }}{{ '<b>' | safe }}{{ none }}{{ missing }}{{ ['<'] }}{{ '<X>' | safe | replace('X', '&') }}{{ 'a<b' | replace('<', '>' | safe) }}{{ '<a>' | replace('a', '&') }}{% endautoescape %}";
    let plain = Environment::new().render_str(source, ()).unwrap();
    assert!(plain.contains("&lt;a &amp; b&gt;<b>"), "{plain}");
    assert_eq!(render_within(LIMITS, source.into(), Value::from(()), None, false).unwrap(), plain);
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
