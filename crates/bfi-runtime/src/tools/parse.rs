//! Tool calls in decoded text: a JSON object or array, bare or fenced, with or without
//! prose around it, and `<tool_call>` blocks.

use serde_json::Value;

use super::ParsedToolCall;
use crate::json_scan::FirstObject;

/// Opens a tool call in the XML form; what follows it is never streamed as text.
pub(crate) const TOOL_CALL_OPEN: &str = "<tool_call>";
pub(super) const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub(crate) const FENCE: &str = "```";
pub(super) const JSON_FENCE: &str = "```json";

/// Parse a complete tool call from decoded text. `None` if not (yet) a call.
pub fn parse_tool_calls(text: &str) -> Option<Vec<ParsedToolCall>> {
    let t = strip_fence(text.trim());
    if t.is_empty() {
        return None;
    }
    if let Some(calls) = from_xml_tool_calls(t) {
        return Some(calls);
    }
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return calls_from_value(&v);
    }
    if let Some(obj) = first_json_object(t) {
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

fn first_json_object(s: &str) -> Option<&str> {
    let object = &s[s.find('{')?..];
    let end = FirstObject::default().close_in(object.as_bytes())?;
    Some(&object[..end])
}

fn from_xml_tool_calls(t: &str) -> Option<Vec<ParsedToolCall>> {
    let mut out = Vec::new();
    let mut rest = t;
    while let Some(start) = rest.find(TOOL_CALL_OPEN) {
        let after = &rest[start + TOOL_CALL_OPEN.len()..];
        let Some(end) = after.find(TOOL_CALL_CLOSE) else {
            break;
        };
        let inner = after[..end].trim();
        if let Ok(v) = serde_json::from_str::<Value>(inner) {
            if let Some(c) = call_from_obj(&v, out.len()) {
                out.push(c);
            }
        }
        rest = &after[end + TOOL_CALL_CLOSE.len()..];
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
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

fn call_from_obj(v: &Value, idx: usize) -> Option<ParsedToolCall> {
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
    Some(ParsedToolCall {
        id: format!("call_bfi_{idx}"),
        name: name.to_string(),
        arguments,
    })
}
