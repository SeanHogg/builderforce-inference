//! A template that refuses a conversation gets it folded, once, on the same limits.

use serde_json::json;

use super::*;
use crate::openai::{ChatPlan, ChatRequest};
use crate::tokenize::Tokenizer;

/// Refuses `system`, `tool`, structured calls and a role that follows itself.
const STRICT: &str = r"{% set ns = namespace(last='') %}{% for m in messages %}{% if m.role in ['system', 'tool'] or m.role == ns.last or m.tool_calls %}{{ raise_exception('refused ' ~ m.role) }}{% endif %}{% set ns.last = m.role %}[{{ m.role }}:{{ m.content }}]{% endfor %}";

/// ChatML that takes only `user` and `assistant`, in turns.
const ALTERNATING: &str = r"{% for m in messages %}{% if m.role not in ['user', 'assistant'] or (loop.index0 % 2 == 0) != (m.role == 'user') %}{{ raise_exception('roles must alternate') }}{% endif %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

fn render(source: &str, messages: serde_json::Value) -> Result<String> {
    render_template(source, Value::from_serialize(messages), None, false)
}

fn plan(source: &str, messages: &[serde_json::Value]) -> ChatPlan {
    let request = json!({ "messages": messages }).to_string();
    ChatRequest::from_json(&request).unwrap().plan(source).unwrap()
}

fn refusal(error: anyhow::Error) -> String {
    match error.downcast() {
        Ok(PromptError::Refused(why)) => why,
        other => panic!("not a refusal: {other:?}"),
    }
}

#[test]
fn regression_an_accepted_conversation_is_not_folded() {
    let source = "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}";
    let messages = [json!({"role": "system", "content": "s"}), json!({"role": "system", "content": "t"})];
    let planned = plan(source, &messages);
    assert_eq!((planned.prompt.as_str(), planned.folded), ("[system:s][system:t]", false));
    assert!(!chat_prompt(source, &[]).unwrap().folded);
}

#[test]
fn regression_every_mix_of_roles_folds_in_order() {
    let cases: [(&[(&str, &str)], &str); 5] = [
        (&[("system", "s"), ("user", "q")], "[user:[System]\ns\n\nq]"),
        (&[("user", "q"), ("system", "s")], "[user:q\n\n[System]\ns]"),
        (&[("system", "s"), ("system", "t")], "[user:[System]\ns\n\n[System]\nt]"),
        (&[("tool", "r"), ("assistant", "a"), ("assistant", "b")], "[user:[Tool result]\nr][assistant:a\n\nb]"),
        (
            &[("user", "q"), ("assistant", "a"), ("tool", "r"), ("user", "u")],
            "[user:q][assistant:a][user:[Tool result]\nr\n\nu]",
        ),
    ];
    for (turns, expected) in cases {
        let messages: Vec<_> = turns.iter().map(|(role, content)| json!({"role": role, "content": content})).collect();
        assert_eq!(render(STRICT, json!(messages)).unwrap(), expected, "{turns:?}");
    }
}

fn call(name: &str, arguments: &str) -> serde_json::Value {
    json!({"id": name, "type": "function", "function": {"name": name, "arguments": arguments}})
}

#[test]
fn regression_calls_and_their_results_stay_as_text_in_order() {
    let messages = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "on it", "tool_calls": [call("read", "{\"p\":1}"), call("list", "{}")]}),
        json!({"role": "tool", "content": "one", "tool_call_id": "read"}),
        json!({"role": "tool", "content": "two", "tool_call_id": "list"}),
    ];
    let planned = plan(STRICT, &messages);
    assert!(planned.folded);
    assert_eq!(
        planned.prompt,
        "[user:q][assistant:on it\n\n[Tool call] id=read\nread {\"p\":1}\n\n[Tool call] id=list\nlist {}]\
         [user:[Tool result] id=read\none\n\n[Tool result] id=list\ntwo]"
    );
}

#[test]
fn regression_an_accepted_tojson_template_sees_no_call_ids() {
    let source = "{% for m in messages %}{{ m | tojson }}{% endfor %}";
    let messages = [
        json!({"role": "assistant", "content": "on it", "tool_calls": [call("read", "{}")]}),
        json!({"role": "tool", "content": "one", "tool_call_id": "read"}),
    ];
    let without_ids = json!([
        {"role": "assistant", "content": "on it", "tool_calls": [
            {"type": "function", "function": {"name": "read", "arguments": "{}"}, "name": "read", "arguments": "{}"}
        ]},
        {"role": "tool", "content": "one", "tool_call_id": "read"},
    ]);
    let planned = plan(source, &messages);
    assert!(!planned.folded);
    assert_eq!(planned.prompt, render(source, without_ids).unwrap());
}

#[test]
fn regression_extending_a_folded_conversation_keeps_its_tokens() {
    let mut tokens: Vec<String> = (0u8..128).map(|b| char::from(b).to_string()).collect();
    tokens.extend(["us", "er"].map(String::from));
    let tok = Tokenizer::from_parts(tokens, vec!["u s".into(), "e r".into()]);
    let messages = [
        json!({"role": "system", "content": "be brief"}),
        json!({"role": "user", "content": "read both"}),
        json!({"role": "assistant", "content": null, "tool_calls": [call("read", "{}"), call("list", "{}")]}),
        json!({"role": "tool", "content": "one"}),
        json!({"role": "tool", "content": "two"}),
        json!({"role": "assistant", "content": "done"}),
        json!({"role": "user", "content": "thanks"}),
    ];
    let ids = |turns: usize| {
        let planned = plan(ALTERNATING, &messages[..turns]);
        assert!(planned.folded);
        tok.encode(&planned.prompt, true).unwrap()
    };
    let whole = ids(messages.len());
    // Each cut ends where the model is asked to answer.
    for turns in [2, 5] {
        let earlier = ids(turns);
        assert!(earlier.len() < whole.len() && whole.starts_with(&earlier), "{turns} messages");
    }
}

#[test]
fn regression_a_second_failure_gives_the_first_reason() {
    let system = json!([{"role": "system", "content": "s"}]);
    let again = "{{ raise_exception('refused ' ~ messages[0].role) }}";
    assert_eq!(refusal(render(again, system.clone()).unwrap_err()), "refused system");
    // Also where the folded render fails for another reason: no other prompt is made.
    let breaks = "{% if messages[0].role == 'system' %}{{ raise_exception('first') }}{% endif %}{{ messages.nope() }}";
    assert_eq!(refusal(render(breaks, system).unwrap_err()), "first");
    let message = ChatMessage { role: "system".into(), content: "s".into() };
    assert!(matches!(chat_prompt(breaks, &[message]), Err(PromptError::Refused(why)) if why == "first"));
}

/// The least of `1..=1 << 20` that `fits`.
fn least(fits: impl Fn(u64) -> bool) -> u64 {
    let (mut low, mut high) = (1, 1 << 20);
    while low < high {
        let mid = (low + high) / 2;
        if fits(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

/// Whether `role`'s one message renders within `limits`; the only failure is the limit.
fn fits(source: &str, role: &str, limits: TemplateLimits) -> bool {
    let messages = Value::from_serialize(json!([{"role": role, "content": "c"}]));
    match render_within(limits, source.into(), messages, None, false) {
        Ok(_) => true,
        Err(e) => {
            let given = matches!(e.downcast_ref(), Some(PromptError::Template(t)) if t.instructions == limits.instructions && t.bytes == limits.bytes);
            assert!(given, "{e}");
            false
        }
    }
}

const REFUSE_SYSTEM: &str = "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}{% endif %}ok";

#[test]
fn regression_both_renders_share_the_instructions() {
    let source = format!("{{% for i in range(1000) %}}{{% endfor %}}{REFUSE_SYSTEM}");
    let limits = |instructions| TemplateLimits { instructions, ..LIMITS };
    let one = least(|n| fits(&source, "user", limits(n)));
    assert!(!fits(&source, "system", limits(one * 3 / 2)));
    assert!(fits(&source, "system", limits(one * 3)));
}

#[test]
fn regression_both_renders_share_the_strings_and_the_output() {
    let built = format!("{{% set x %}}{{{{ 'x' * 1000 }}}}{{% endset %}}{REFUSE_SYSTEM}");
    let written = format!("{}{REFUSE_SYSTEM}", "A".repeat(1000));
    let limits = |bytes| TemplateLimits { bytes, ..LIMITS };
    for source in [built, written] {
        assert!(fits(&source, "user", limits(1500)), "{source}");
        assert!(!fits(&source, "system", limits(1500)), "{source}");
        assert!(fits(&source, "system", limits(3000)), "{source}");
    }
}
