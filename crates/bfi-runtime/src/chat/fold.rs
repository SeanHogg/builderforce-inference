//! A conversation as a template that refused it may still take it: only user and assistant
//! turns come of `system` and `tool`, no role follows itself, and an assistant's calls are
//! part of its text. Order and content are kept, and so are the ids and names that pair a
//! result with its call. A turn is made of its own message, and of the ones after it only
//! where they have the same role, which are joined to its end.

use std::collections::btree_map::{BTreeMap, Entry};

use minijinja::value::ValueKind;
use minijinja::Value;

const SYSTEM: &str = "[System]";
const TOOL_RESULT: &str = "[Tool result]";
const TOOL_CALL: &str = "[Tool call]";

/// The fields whose values are joined; of any other field the first one stays.
const TEXT_FIELDS: [&str; 2] = ["content", "reasoning_content"];

type Fields = BTreeMap<String, Value>;

/// `messages` folded, or `None` where there is nothing to change.
pub(super) fn fold(messages: &Value) -> Option<Value> {
    let mut groups: Vec<Group> = Vec::new();
    let mut changed = false;
    for message in messages.try_iter().ok()? {
        let rewritten = rewrite(&message);
        changed |= rewritten.is_some();
        let turn = rewritten.unwrap_or(message);
        let role = role(&turn);
        match groups.last_mut().filter(|group| role.is_some() && group.role == role) {
            Some(group) => {
                group.add(&turn);
                changed = true;
            }
            None => groups.push(Group { role, first: turn, joined: None }),
        }
    }
    changed.then(|| Value::from(groups.into_iter().map(Group::finish).collect::<Vec<_>>()))
}

/// Turns of one role, in order. Each joined text grows in place and is made a value once,
/// so a long run costs no more than its length.
struct Group {
    role: Option<String>,
    first: Value,
    /// Set once a second turn joins: a turn alone stays the value it was.
    joined: Option<Joined>,
}

impl Group {
    fn add(&mut self, next: &Value) {
        let first = &self.first;
        self.joined
            .get_or_insert_with(|| {
                let mut joined = Joined::default();
                joined.add(first);
                joined
            })
            .add(next);
    }

    fn finish(self) -> Value {
        self.joined.map_or(self.first, Joined::finish)
    }
}

#[derive(Default)]
struct Joined {
    fields: Fields,
    texts: BTreeMap<String, Text>,
}

impl Joined {
    fn add(&mut self, message: &Value) {
        for (key, value) in fields_of(message) {
            if !TEXT_FIELDS.contains(&key.as_str()) {
                self.fields.entry(key).or_insert(value);
                continue;
            }
            match self.texts.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(Text { first: value, joined: None });
                }
                Entry::Occupied(mut slot) => slot.get_mut().add(&value),
            }
        }
    }

    fn finish(mut self) -> Value {
        self.fields.extend(self.texts.into_iter().map(|(key, text)| (key, text.finish())));
        Value::from(self.fields)
    }
}

/// One joined field. A value nothing is added to stays as it was.
struct Text {
    first: Value,
    joined: Option<String>,
}

impl Text {
    fn add(&mut self, more: &Value) {
        let first = &self.first;
        append(self.joined.get_or_insert_with(|| text_of(first)), &text_of(more));
    }

    fn finish(self) -> Value {
        self.joined.map_or(self.first, Value::from)
    }
}

/// The turn for a message that cannot stay as it is.
fn rewrite(message: &Value) -> Option<Value> {
    let label = match role(message).as_deref() {
        Some("system") => Some(SYSTEM.to_string()),
        Some("tool") => {
            let tags = [("name", attr(message, "name")), ("id", attr(message, "tool_call_id"))];
            Some(tagged(TOOL_RESULT, &tags))
        }
        _ => None,
    };
    let calls = attr(message, "tool_calls");
    let calls: Vec<String> = match calls.kind() {
        ValueKind::Seq => calls.try_iter().ok()?.map(|call| call_text(&call)).collect(),
        _ => Vec::new(),
    };
    if label.is_none() && calls.is_empty() {
        return None;
    }
    let mut text = text_of(&attr(message, "content"));
    let mut fields = match label {
        Some(label) => {
            text = format!("{label}\n{text}");
            Fields::from([("role".to_string(), Value::from("user"))])
        }
        None => fields_of(message),
    };
    fields.remove("tool_calls");
    calls.iter().for_each(|call| append(&mut text, call));
    fields.insert("content".into(), Value::from(text));
    Some(Value::from(fields))
}

/// `label`, followed by those of `tags` that have a value.
fn tagged(label: &str, tags: &[(&str, Value)]) -> String {
    let mut line = label.to_string();
    for (key, value) in tags {
        let value = text_of(value);
        if !value.is_empty() {
            line.push_str(&format!(" {key}={value}"));
        }
    }
    line
}

pub(super) fn attr(value: &Value, name: &str) -> Value {
    value.get_attr(name).unwrap_or_default()
}

fn role(message: &Value) -> Option<String> {
    attr(message, "role").as_str().map(str::to_string)
}

fn fields_of(message: &Value) -> Fields {
    let keys = message.try_iter().into_iter().flatten();
    keys.filter_map(|key| {
        let name = key.as_str()?.to_string();
        let value = message.get_item(&key).unwrap_or_default();
        Some((name, value))
    })
    .collect()
}

fn append(text: &mut String, more: &str) {
    if !text.is_empty() && !more.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(more);
}

/// Content as text: a string, the text of parts that are all text, else its JSON.
fn text_of(content: &Value) -> String {
    if content.is_undefined() || content.is_none() {
        return String::new();
    }
    if let Some(text) = content.as_str() {
        return text.to_string();
    }
    parts_text(content).unwrap_or_else(|| serde_json::to_string(content).unwrap_or_else(|_| content.to_string()))
}

fn parts_text(content: &Value) -> Option<String> {
    if content.kind() != ValueKind::Seq {
        return None;
    }
    content
        .try_iter()
        .ok()?
        .map(|part| {
            let text = attr(&part, "text");
            text.as_str().filter(|_| attr(&part, "type").as_str() == Some("text")).map(str::to_string)
        })
        .collect()
}

/// A call's id, if it has one, then its name and arguments, read from its `function` or
/// from itself.
fn call_text(call: &Value) -> String {
    let function = attr(call, "function");
    let function = if function.is_undefined() { call.clone() } else { function };
    let header = tagged(TOOL_CALL, &[("id", attr(call, "id"))]);
    let name = text_of(&attr(&function, "name"));
    let arguments = text_of(&attr(&function, "arguments"));
    format!("{header}\n{name} {arguments}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn value(v: serde_json::Value) -> Value {
        Value::from_serialize(v)
    }

    /// Each folded turn's role and content.
    fn folded(messages: serde_json::Value) -> Vec<(String, String)> {
        let turns = fold(&value(messages)).unwrap();
        let pair = |turn: Value| (role(&turn).unwrap(), text_of(&attr(&turn, "content")));
        turns.try_iter().unwrap().map(pair).collect()
    }

    #[test]
    fn content_of_any_shape_is_kept_as_text() {
        assert_eq!(text_of(&value(json!(null))), "");
        assert_eq!(text_of(&value(json!("a"))), "a");
        assert_eq!(text_of(&value(json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]))), "ab");
        let mixed = text_of(&value(json!([{"type": "text", "text": "a"}, {"type": "image", "url": "u"}])));
        assert!(mixed.contains("\"a\"") && mixed.contains("\"u\""), "{mixed}");
    }

    #[test]
    fn a_call_is_read_from_its_function_or_itself() {
        let wrapped = json!({"type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}});
        assert_eq!(call_text(&value(wrapped)), "[Tool call]\nf {\"a\":1}");
        assert_eq!(call_text(&value(json!({"name": "f", "arguments": {"a": 1}}))), "[Tool call]\nf {\"a\":1}");
    }

    #[test]
    fn only_tags_with_a_value_follow_a_label() {
        let tags = [("name", value(json!(null))), ("id", value(json!("c1"))), ("x", Value::UNDEFINED)];
        assert_eq!(tagged(TOOL_RESULT, &tags), "[Tool result] id=c1");
        assert_eq!(tagged(TOOL_CALL, &[]), TOOL_CALL);
    }

    #[test]
    fn joined_turns_keep_the_fields_of_both() {
        let first = value(json!({"role": "assistant", "content": "a", "reasoning_content": "r"}));
        let next = value(json!({"role": "assistant", "content": "b", "reasoning_content": "s", "name": "n"}));
        let mut group = Group { role: role(&first), first, joined: None };
        group.add(&next);
        let joined = group.finish();
        assert_eq!(text_of(&attr(&joined, "content")), "a\n\nb");
        assert_eq!(text_of(&attr(&joined, "reasoning_content")), "r\n\ns");
        assert_eq!(text_of(&attr(&joined, "name")), "n");
    }

    #[test]
    fn regression_a_value_nothing_is_added_to_stays_as_it_was() {
        let parts = json!([{"type": "text", "text": "a"}]);
        let alone = json!({"role": "assistant", "content": parts});
        let messages = json!([{"role": "system", "content": "s"}, alone, {"role": "user", "content": parts}]);
        let turns = fold(&value(messages)).unwrap();
        assert_eq!(turns.get_item(&Value::from(1)).unwrap(), value(alone));

        let pair = json!([{"role": "user", "content": parts}, {"role": "user", "reasoning_content": parts}]);
        let joined = fold(&value(pair)).unwrap().get_item(&Value::from(0)).unwrap();
        assert_eq!(attr(&joined, "content"), value(parts.clone()));
        assert_eq!(attr(&joined, "reasoning_content"), value(parts));
    }

    #[test]
    fn regression_a_long_run_of_one_role_joins_in_order() {
        let rows: Vec<_> = (0..1000).map(|i| json!({"role": "user", "content": i.to_string()})).collect();
        let expected: Vec<String> = (0..1000).map(|i| i.to_string()).collect();
        assert_eq!(folded(json!(rows)), [("user".to_string(), expected.join("\n\n"))]);
    }

    #[test]
    fn regression_parallel_results_are_paired_with_their_calls() {
        let call = |id: &str| json!({"id": id, "function": {"name": "read", "arguments": "{}"}});
        let turns = folded(json!([
            {"role": "assistant", "content": "on it", "tool_calls": [call("c1"), call("c2")]},
            {"role": "tool", "content": "two", "tool_call_id": "c2", "name": "read"},
            {"role": "tool", "content": "one", "tool_call_id": "c1"},
            {"role": "tool", "content": "three", "name": "list"},
        ]));
        let calls = "on it\n\n[Tool call] id=c1\nread {}\n\n[Tool call] id=c2\nread {}";
        let results = "[Tool result] name=read id=c2\ntwo\n\n[Tool result] id=c1\none\n\n[Tool result] name=list\nthree";
        assert_eq!(turns, [("assistant".to_string(), calls.to_string()), ("user".to_string(), results.to_string())]);
    }

    #[test]
    fn nothing_to_change_is_none() {
        let talk = json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "tool_calls": []}]);
        assert_eq!(fold(&value(talk)), None);
        assert_eq!(fold(&Value::from(())), None);
    }
}
