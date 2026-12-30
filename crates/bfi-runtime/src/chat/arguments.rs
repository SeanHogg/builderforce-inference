//! The arguments of an assistant's calls, as a template takes them. A request has them as
//! JSON text, which most templates print. GLM's walk them as a map: with text they leave the
//! arguments out, or fail. Others put them through `tojson`, which would quote the text.

use minijinja::value::ValueKind;
use minijinja::{context, Environment, Value};
use serde_json::{json, Value as Json};

use super::fold::attr;
use super::{limits, TemplateLimits};

/// The name the calls of [`shows`] give their one argument.
const MARKER: &str = "bfi_argument";

/// The arguments of those calls as a request has them.
const MARKED: &str = r#"{"bfi_argument":""}"#;

/// `messages` with the arguments of their calls in the form `template` puts into its text:
/// as they are, or as objects where it takes them only so.
pub(super) fn for_template(env: &mut Environment, template: &str, limits: TemplateLimits, messages: Value) -> Value {
    // The trial is short whatever the history is, so the history is read only if it has to be.
    if !any_not_an_object(&messages) || !only_as_objects(env, template, limits) {
        return messages;
    }
    as_objects(&messages).unwrap_or(messages)
}

/// Whether a call has arguments that are not an object yet, or none.
fn any_not_an_object(messages: &Value) -> bool {
    items(messages).any(|message| {
        items(&attr(&message, "tool_calls")).any(|call| {
            let function = attr(&call, "function");
            let of = if function.kind() == ValueKind::Map { function } else { call };
            attr(&of, "arguments").kind() != ValueKind::Map
        })
    })
}

/// The items of `list`, or nothing where it is no list.
fn items(list: &Value) -> impl Iterator<Item = Value> {
    let list = Some(list).filter(|list| list.kind() == ValueKind::Seq);
    list.and_then(|list| list.try_iter().ok()).into_iter().flatten()
}

/// `messages` with the arguments that are the text of a JSON object as that object, and an
/// empty object for blank ones and `null`. `None` where there are neither.
fn as_objects(messages: &Value) -> Option<Value> {
    let mut messages = serde_json::to_value(messages).ok()?;
    let mut changed = false;
    for message in messages.as_array_mut()? {
        let Some(calls) = message.get_mut("tool_calls").and_then(Json::as_array_mut) else {
            continue;
        };
        for call in calls {
            changed |= call.get_mut("arguments").is_some_and(make_object);
            if let Some(function) = call.get_mut("function").and_then(Json::as_object_mut) {
                changed |= make_object(function.entry("arguments").or_insert(Json::Null));
            }
        }
    }
    changed.then(|| Value::from_serialize(&messages))
}

/// Whether `arguments` were the text of an object, or nothing, and now are the object.
fn make_object(arguments: &mut Json) -> bool {
    let object = match arguments {
        Json::Null => json!({}),
        Json::String(text) if text.trim().is_empty() => json!({}),
        Json::String(text) => match serde_json::from_str(text) {
            Ok(object @ Json::Object(_)) => object,
            _ => return false,
        },
        _ => return false,
    };
    *arguments = object;
    true
}

/// Whether `template` puts the arguments of a call into its text only where they are an
/// object. Found by rendering one short conversation of each kind: what a template does with
/// them cannot be read off its source.
fn only_as_objects(env: &mut Environment, template: &str, limits: TemplateLimits) -> bool {
    // Text that comes out quoted or escaped is not what the model was trained to write.
    !shows(env, template, limits, json!(MARKED), MARKED) && shows(env, template, limits, json!({ MARKER: "" }), MARKER)
}

/// Whether `shown` is in the text of `template` for a call with `arguments`. It may run a
/// tenth of the instructions of a render for that, and what its strings take is part of the
/// render's room.
fn shows(env: &mut Environment, template: &str, limits: TemplateLimits, arguments: Json, shown: &str) -> bool {
    let mut left = TemplateLimits { instructions: limits.instructions / 10, bytes: limits.bytes / 10 };
    env.set_fuel(Some(left.instructions));
    // Some templates refuse a call without a tool, or an id that has not nine letters and digits.
    let id = "bfi000001";
    let function = json!({ "name": "f", "arguments": arguments });
    let call = json!({ "id": id, "type": "function", "function": function, "name": "f", "arguments": arguments });
    let messages = json!([
        { "role": "user", "content": "a" },
        { "role": "assistant", "content": "", "tool_calls": [call] },
        { "role": "tool", "content": "b", "name": "f", "tool_call_id": id },
    ]);
    let parameters = json!({ "type": "object", "properties": {} });
    let tools = json!([{ "type": "function", "function": { "name": "f", "description": "d", "parameters": parameters } }]);
    let context = context! {
        messages => Value::from_serialize(&messages),
        tools => Value::from_serialize(&tools),
        add_generation_prompt => false,
        bos_token => "",
        eos_token => "",
    };
    let Ok(template) = env.get_template(template) else {
        return false;
    };
    limits::render(&template, context, limits, &mut left).is_ok_and(|text| text.contains(shown))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{render_template, LIMITS};

    fn talk(arguments: Json) -> Value {
        let call = json!({ "function": { "name": "f", "arguments": arguments } });
        Value::from_serialize(json!([{ "role": "user", "content": "a" }, { "role": "assistant", "tool_calls": [call] }]))
    }

    #[test]
    fn only_the_text_of_an_object_and_nothing_at_all_become_objects() {
        assert_eq!(as_objects(&talk(json!("{\"a\":[1,\"x\"]}"))), Some(talk(json!({ "a": [1, "x"] }))));
        for nothing in [json!(""), json!(" \n"), json!(null)] {
            assert_eq!(as_objects(&talk(nothing.clone())), Some(talk(json!({}))), "{nothing}");
        }
        for same in [json!("{\"a\":"), json!("[1]"), json!("1"), json!({ "a": 1 })] {
            assert_eq!(as_objects(&talk(same.clone())), None, "{same}");
        }
        let plain = Value::from_serialize(json!([{ "role": "user", "content": "{\"arguments\":\"{}\"}" }]));
        assert_eq!(as_objects(&plain), None);
        assert_eq!(as_objects(&Value::from(())), None);
    }

    #[test]
    fn the_trial_runs_only_for_a_call_whose_arguments_are_no_object() {
        for (arguments, expected) in [(json!("{}"), true), (json!(""), true), (json!(null), true), (json!({ "a": 1 }), false)] {
            assert_eq!(any_not_an_object(&talk(arguments.clone())), expected, "{arguments}");
        }
        let missing = json!([{ "role": "assistant", "tool_calls": [{ "function": { "name": "f" } }] }]);
        assert!(any_not_an_object(&Value::from_serialize(&missing)));
        for none in [json!([{ "role": "user", "content": "a" }, { "role": "assistant", "tool_calls": null }]), json!(null), json!("a")] {
            assert!(!any_not_an_object(&Value::from_serialize(&none)), "{none}");
        }
    }

    #[test]
    fn both_places_of_the_arguments_are_parsed() {
        let call = |arguments: Json| json!({ "name": "f", "arguments": arguments, "function": { "name": "f", "arguments": arguments } });
        let messages = |arguments: Json| Value::from_serialize(json!([{ "role": "assistant", "tool_calls": [call(arguments)] }]));
        assert_eq!(as_objects(&messages(json!("{\"a\":1}"))), Some(messages(json!({ "a": 1 }))));
    }

    /// Each call's arguments, as `body` writes them.
    fn template(body: &str) -> String {
        format!("{{% for m in messages %}}{{% for c in m.tool_calls or [] %}}{{% set a = c.function.arguments %}}{body}{{% endfor %}}{{% endfor %}}")
    }

    #[test]
    fn a_template_gets_the_arguments_in_the_form_it_shows() {
        let cases = [
            // Shown as text, so the text stays as the client wrote it.
            ("{{ a }}", "{\"b\": 1}"),
            ("{{ a if a is string else a | tojson }}", "{\"b\": 1}"),
            // Left out as text.
            ("{% if a is mapping %}{% for k, v in a | items %}{{ k }}={{ v }};{% endfor %}{% endif %}", "b=1;"),
            // An error as text.
            ("{% for k, v in a.items() %}{{ k }}={{ v }};{% endfor %}", "b=1;"),
            // In neither form.
            ("call", "call"),
        ];
        for (body, expected) in cases {
            let text = render_template(template(body).as_str(), talk(json!("{\"b\": 1}")), None, false).unwrap();
            assert_eq!(text, expected, "{body}");
        }
    }

    #[test]
    fn regression_a_template_with_only_tojson_does_not_quote_the_arguments() {
        // regression: the argument's name inside the quoted text counted as shown.
        for (body, expected) in [("{{ a | tojson }}", "{\"b\":1}"), ("{{ a | tojson(ensure_ascii=False) }}", "{\"b\": 1}")] {
            let text = render_template(template(body).as_str(), talk(json!("{\"b\": 1}")), None, false).unwrap();
            assert_eq!(text, expected, "{body}");
        }
    }

    #[test]
    fn regression_the_trial_has_the_tool_and_the_call_id_a_template_asks_for() {
        // regression: a template that refuses a call without them failed in both forms, and
        // got the text.
        let source = concat!(
            "{% if not tools %}{{ raise_exception('no tools') }}{% endif %}{% for m in messages %}",
            "{% if m.role == 'tool' and not m.tool_call_id %}{{ raise_exception('whose result') }}{% endif %}",
            "{% for c in m.tool_calls or [] %}{% if c.id | length != 9 %}{{ raise_exception('no id') }}{% endif %}",
            "{{ c.function.arguments | tojson }}{% endfor %}{% endfor %}"
        );
        let messages = json!([
            { "role": "assistant", "tool_calls": [{ "id": "abcdefgh1", "function": { "name": "f", "arguments": "{\"b\": 1}" } }] },
            { "role": "tool", "tool_call_id": "abcdefgh1", "content": "x" },
        ]);
        let tools = json!([{ "type": "function", "function": { "name": "f" } }]);
        assert_eq!(render_template(source, Value::from_serialize(&messages), Some(&tools), false).unwrap(), "{\"b\":1}");
    }

    #[test]
    fn a_template_that_does_not_end_is_given_up() {
        let source = template("{% for i in range(9999) %}{% for j in range(9999) %}{{ a }}{% endfor %}{% endfor %}");
        let mut env = Environment::new();
        let room = limits::bound(&mut env, LIMITS);
        crate::jinja_compat::install(&mut env, room);
        env.add_template("chat", &source).unwrap();
        assert!(!only_as_objects(&mut env, "chat", LIMITS));
    }
}
