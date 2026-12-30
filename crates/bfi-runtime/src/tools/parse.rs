//! Tool calls in decoded text: a JSON object or array, bare or fenced, with or without
//! prose around it, and the blocks of [`super::markup`].

use serde_json::Value;

use super::markup::Blocks;
use super::{OfferedTools, ParsedToolCall};
use crate::json_scan::FirstObject;

pub(crate) const FENCE: &str = "```";
pub(super) const JSON_FENCE: &str = "```json";

/// Parse a complete tool call from the text of a reply to a request with `tools`. `None` if
/// not (yet) a call.
pub fn parse_tool_calls(text: &str, tools: &OfferedTools) -> Option<Vec<ParsedToolCall>> {
    let t = strip_fence(text.trim());
    if t.is_empty() {
        return None;
    }
    let mut blocks = Blocks::read(t, tools);
    if !blocks.calls.is_empty() {
        return Some(std::mem::take(&mut blocks.calls));
    }
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return calls_from_value(&v);
    }
    if let Some(obj) = first_json_object(t, &blocks) {
        if let Ok(v) = serde_json::from_str::<Value>(obj) {
            return calls_from_value(&v);
        }
    }
    None
}

fn strip_fence(s: &str) -> &str {
    let s = open_fence(s.trim());
    s.strip_suffix(FENCE).unwrap_or(s).trim()
}

/// Trimmed text without the code fence it opens with, if any.
pub(super) fn open_fence(s: &str) -> &str {
    s.strip_prefix(JSON_FENCE).or_else(|| s.strip_prefix(FENCE)).unwrap_or(s).trim()
}

/// The first `{…}` of `s`, unless it is in the arguments of one of its `blocks`.
fn first_json_object<'a>(s: &'a str, blocks: &Blocks) -> Option<&'a str> {
    let at = s.find('{')?;
    if blocks.in_arguments(at) {
        return None;
    }
    let object = &s[at..];
    let end = FirstObject::default().close_in(object.as_bytes())?;
    Some(&object[..end])
}

fn calls_from_value(v: &Value) -> Option<Vec<ParsedToolCall>> {
    if let Some(arr) = v.as_array() {
        let mut out = Vec::new();
        for item in arr {
            if let Some(c) = call_from_obj(item, out.len()) {
                out.push(c);
            }
        }
        return if out.is_empty() { None } else { Some(out) };
    }
    if let Some(arr) = v.get("tool_calls").and_then(Value::as_array) {
        let mut out = Vec::new();
        for item in arr {
            if let Some(c) = call_from_obj(item, out.len()) {
                out.push(c);
            }
        }
        return if out.is_empty() { None } else { Some(out) };
    }
    call_from_obj(v, 0).map(|c| vec![c])
}

pub(super) fn call_from_obj(v: &Value, idx: usize) -> Option<ParsedToolCall> {
    let name = v
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| {
            v.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
        })?
        .trim();
    if name.is_empty() {
        return None;
    }
    let args = v
        .get("arguments")
        .or_else(|| v.get("input"))
        .or_else(|| {
            v.get("function")
                .and_then(|f| f.get("arguments"))
        });
    let arguments = match args {
        None => "{}".into(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    Some(ParsedToolCall::numbered(idx, name, arguments))
}

impl ParsedToolCall {
    /// The call of this number in a reply, which its id tells.
    pub(super) fn numbered(number: usize, name: &str, arguments: String) -> Self {
        Self { id: format!("call_bfi_{number}"), name: name.to_string(), arguments }
    }
}
