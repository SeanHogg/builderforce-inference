//! Constrained decoding: the output constraints a [`SampleParams`] carries (an id-union
//! or literal grammar, a JSON object, a forced tool call) as masks over the logits.

use std::collections::HashSet;

use super::SampleParams;
use crate::tools::ToolChoice;

/// Whether `p` has an output constraint for [`apply_constraint`] to apply. Without one
/// the logits are sampled as the model produced them, with no masked copy.
pub(crate) fn constrains(p: &SampleParams) -> bool {
    p.grammar.is_some() || p.json_object || p.tool_choice.constrains()
}

/// Constrained decoding (M4).
///
/// Grammar subset understood here (not full GBNF):
/// - `root ::= id(N) | id(M) | ...` — only those token ids may be sampled
///   (no tokenizer; used by unit tests and as an escape hatch).
/// - `root ::= "literal"` — decoded pieces must stay a prefix of `literal`
///   (needs [`apply_constraint`] + a decode fn; Engine passes tokenizer.decode).
/// - `json_object: true` — decoded text must remain a prefix of a JSON object
///   `{ ... }`. Brace/string scan only; not JSON Schema.
///
/// Anything else is treated as unconstrained (full GBNF is out of scope).
pub fn apply_constraint(
    logits: &mut [f32],
    generated: &[u32],
    p: &SampleParams,
    decode: impl Fn(u32) -> String,
) {
    if !constrains(p) {
        return;
    }
    if let Some(g) = p.grammar.as_deref() {
        if let Some(allowed) = parse_id_union(g) {
            mask_ids(logits, &allowed);
            return;
        }
    }
    let so_far: String = generated.iter().map(|&id| decode(id)).collect();
    for (i, l) in logits.iter_mut().enumerate() {
        let piece = decode(i as u32);
        if !token_allowed(&so_far, &piece, p) {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// `-inf` for every id outside `allowed` (an id-union grammar).
pub(super) fn mask_ids(logits: &mut [f32], allowed: &HashSet<u32>) {
    for (i, l) in logits.iter_mut().enumerate() {
        if !allowed.contains(&(i as u32)) {
            *l = f32::NEG_INFINITY;
        }
    }
}

fn token_allowed(so_far: &str, piece: &str, p: &SampleParams) -> bool {
    let next = format!("{so_far}{piece}");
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
            return lit.starts_with(&next);
        }
    }
    true
}

/// `name` field of a JSON tool-call prefix must stay on an allowed / required name.
pub(crate) fn tool_call_prefix_ok(s: &str, choice: &ToolChoice, names: &[String]) -> bool {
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

/// `root ::= id(1) | id(2)` — token-id union, no tokenizer required.
pub(super) fn parse_id_union(g: &str) -> Option<HashSet<u32>> {
    let rest = strip_root(g)?;
    let mut set = HashSet::new();
    for part in rest.split('|') {
        let p = part.trim();
        let inner = p.strip_prefix("id(")?.strip_suffix(')')?.trim();
        set.insert(inner.parse().ok()?);
    }
    if set.is_empty() {
        None
    } else {
        Some(set)
    }
}

/// `root ::= "hello"` — character-literal (no escapes besides the closing quote).
fn parse_literal_root(g: &str) -> Option<String> {
    let rest = strip_root(g)?;
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn strip_root(g: &str) -> Option<&str> {
    let s = g.trim();
    let rest = s.strip_prefix("root")?.trim();
    Some(rest.strip_prefix("::=")?.trim())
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
