//! The constraint mask as it was before [`super::super::prefix`]: every piece judged by
//! rescanning the whole reply. The differential tests hold the new one to it.

use super::super::constraint::{parse_id_union, parse_literal_root};
use super::super::SampleParams;
use crate::test_work::{add, Work};
use crate::tools::ToolChoice;

pub(super) fn apply_constraint(
    logits: &mut [f32],
    generated: &[u32],
    p: &SampleParams,
    decode: impl Fn(u32) -> String,
) {
    if let Some(g) = p.grammar.as_deref() {
        if let Some(allowed) = parse_id_union(g) {
            for (i, l) in logits.iter_mut().enumerate() {
                if !allowed.contains(&(i as u32)) {
                    *l = f32::NEG_INFINITY;
                }
            }
            return;
        }
    }
    add(Work::Decoded, generated.len() + logits.len());
    let so_far: String = generated.iter().map(|&id| decode(id)).collect();
    for (i, l) in logits.iter_mut().enumerate() {
        let piece = decode(i as u32);
        if !token_allowed(&so_far, &piece, p) {
            *l = f32::NEG_INFINITY;
        }
    }
}

fn token_allowed(so_far: &str, piece: &str, p: &SampleParams) -> bool {
    let next = format!("{so_far}{piece}");
    add(Work::Scanned, next.len());
    if (p.json_object || p.tool_choice.constrains()) && !json_object_prefix_ok(&next) {
        return false;
    }
    if p.tool_choice.constrains() && !tool_call_prefix_ok(&next, &p.tool_choice, &p.tool_names) {
        return false;
    }
    if let Some(g) = p.grammar.as_deref() {
        if parse_id_union(g).is_some() {
            return true;
        }
        if let Some(lit) = parse_literal_root(g) {
            return lit.starts_with(next.as_str());
        }
    }
    true
}

/// `name` field of a JSON tool-call prefix must stay on an allowed / required name.
fn tool_call_prefix_ok(s: &str, choice: &ToolChoice, names: &[String]) -> bool {
    if !json_object_prefix_ok(s) {
        return false;
    }
    let required = match choice {
        ToolChoice::Named(n) => Some(n.as_str()),
        ToolChoice::Required => None,
        _ => return true,
    };
    match json_name_so_far(s) {
        NameSoFar::Missing => true,
        NameSoFar::Partial(p) => {
            if let Some(req) = required {
                req.starts_with(&p)
            } else {
                names.is_empty() || names.iter().any(|n| n.starts_with(&p))
            }
        }
        NameSoFar::Complete(n) => {
            if let Some(req) = required {
                n == req
            } else {
                names.is_empty() || names.iter().any(|t| t == &n)
            }
        }
        NameSoFar::Invalid => false,
    }
}

enum NameSoFar {
    Missing,
    Partial(String),
    Complete(String),
    Invalid,
}

fn json_name_so_far(s: &str) -> NameSoFar {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 6 <= bytes.len() {
        if &bytes[i..i + 6] == b"\"name\"" {
            let mut j = i + 6;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= bytes.len() {
                return NameSoFar::Missing;
            }
            if bytes[j] != b':' {
                i += 1;
                continue;
            }
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= bytes.len() {
                return NameSoFar::Partial(String::new());
            }
            if bytes[j] != b'"' {
                return NameSoFar::Invalid;
            }
            j += 1;
            let val_start = j;
            let mut escaped = false;
            let mut closed = false;
            while j < bytes.len() {
                let c = bytes[j];
                if escaped {
                    escaped = false;
                    j += 1;
                    continue;
                }
                if c == b'\\' {
                    escaped = true;
                    j += 1;
                    continue;
                }
                if c == b'"' {
                    closed = true;
                    break;
                }
                j += 1;
            }
            let partial = String::from_utf8_lossy(&bytes[val_start..j]).into_owned();
            return if closed {
                NameSoFar::Complete(partial)
            } else {
                NameSoFar::Partial(partial)
            };
        }
        i += 1;
    }
    NameSoFar::Missing
}

/// True if `s` is empty/whitespace, a complete JSON object, or a brace-balanced
/// prefix of one (incomplete strings allowed). First non-ws char must be `{`.
fn json_object_prefix_ok(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == b.len() {
        return true;
    }
    if b[i] != b'{' {
        return false;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    while i < b.len() {
        let c = b[i];
        if in_string {
            if escape {
                escape = false;
            } else if c == b'\\' {
                escape = true;
            } else if c == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => in_string = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
                if depth == 0 {
                    i += 1;
                    while i < b.len() {
                        if !b[i].is_ascii_whitespace() {
                            return false;
                        }
                        i += 1;
                    }
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    in_string || escape || depth > 0
}
