//! Constrained decoding: the output constraints a [`SampleParams`] carries (an id-union
//! or literal grammar, a JSON object, a forced tool call) as masks over the logits.

use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::HashSet;

use super::prefix::ReplyPrefix;
use super::SampleParams;
use crate::prompt_error::PromptError;
use crate::tokenize::Tokenizer;

/// Whether `p` has an output constraint for [`apply_constraint`] to apply. Without one
/// the logits are sampled as the model produced them, with no masked copy.
pub(crate) fn constrains(p: &SampleParams) -> bool {
    p.grammar.is_some() || p.json_object || p.tool_choice.constrains()
}

/// `tok.decode(&[id])` for every id of the vocabulary, "" where that fails: what a
/// constrained decode judges at every token, so a host builds it once per loaded model.
///
/// Holds one `String` per id: 24 bytes plus its text on a 64-bit host, about 6 MB for a
/// 150,000-token vocabulary (the text itself is about 1 MB).
pub fn token_pieces(tok: &Tokenizer) -> Vec<String> {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::Decoded, tok.n_vocab());
    (0..tok.n_vocab() as u32).map(|id| tok.decode(&[id]).unwrap_or_default()).collect()
}

/// `logits` with `p`'s output constraint applied after `generated`: the logits themselves,
/// uncopied, when there is none, else a masked copy. `pieces` lends the host's
/// [`token_pieces`] (an id past its end is ""), asked for only when the text matters.
pub(crate) fn masked<'a, 'p>(
    logits: &'a [f32],
    generated: &[u32],
    p: &SampleParams,
    pieces: impl FnOnce() -> &'p [String],
) -> Cow<'a, [f32]> {
    if !constrains(p) {
        return Cow::Borrowed(logits);
    }
    if let Some(allowed) = p.grammar.as_deref().and_then(parse_id_union) {
        let mut values = vec![f32::NEG_INFINITY; logits.len()];
        for (id, value) in allowed_logits(logits, &allowed) {
            values[id as usize] = value;
        }
        return Cow::Owned(values);
    }
    let pieces = LazyCell::new(pieces);
    let mut masked = logits.to_vec();
    constrain_text(&mut masked, generated, p, |id| pieces.get(id as usize).map_or("", String::as_str));
    Cow::Owned(masked)
}

/// [`masked`] for the next token of a decode loop. A reply whose text is constrained ends by
/// itself where it is complete ([`ReplyPrefix::complete`]), so before that no token may end
/// the turn. A constraint that leaves nothing to say is an error, not a token.
pub(crate) fn masked_next<'a, 'p>(
    logits: &'a [f32],
    generated: &[u32],
    p: &SampleParams,
    tok: &Tokenizer,
    pieces: impl FnOnce() -> &'p [String],
) -> Result<Cow<'a, [f32]>, PromptError> {
    let mut masked = masked(logits, generated, p, pieces);
    let Cow::Owned(values) = &mut masked else {
        return Ok(masked);
    };
    let possible = |values: &[f32]| values.iter().any(|&l| l > f32::NEG_INFINITY);
    if ReplyPrefix::new(p).is_some() {
        for &id in tok.ends().ids() {
            // The metadata may name an id outside the vocabulary.
            if let Some(l) = values.get_mut(id as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if !possible(values) && possible(logits) {
        return Err(PromptError::Unsatisfiable);
    }
    Ok(masked)
}

/// Constrained decoding (M4).
///
/// Grammar subset understood here (not full GBNF):
/// - `root ::= id(N) | id(M) | ...` — only those token ids may be sampled
///   (no tokenizer; used by unit tests and as an escape hatch).
/// - `root ::= "literal"` — decoded pieces must stay a prefix of `literal`
///   (needs [`apply_constraint`] + a decode fn; Engine passes its [`token_pieces`]).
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
    if let Some(allowed) = p.grammar.as_deref().and_then(parse_id_union) {
        for (i, l) in logits.iter_mut().enumerate() {
            if !allowed.contains(&(i as u32)) {
                *l = f32::NEG_INFINITY;
            }
        }
        return;
    }
    constrain_text(logits, generated, p, decode);
}

/// Read the in-range logits in set order. A consumer that breaks ties by id
/// must do so explicitly because this order is arbitrary.
pub(super) fn allowed_logits<'a>(
    logits: &'a [f32],
    allowed: &'a HashSet<u32>,
) -> impl Iterator<Item = (u32, f32)> + 'a {
    allowed.iter().filter_map(|&id| {
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::AllowedId, 1);
        logits.get(id as usize).map(|&value| (id, value))
    })
}

/// A text constraint reads the reply so far once and each vocabulary piece once.
fn constrain_text<S: AsRef<str>>(logits: &mut [f32], generated: &[u32], p: &SampleParams, piece: impl Fn(u32) -> S) {
    let Some(mut so_far) = ReplyPrefix::new(p) else {
        return;
    };
    for &id in generated {
        so_far.push(piece(id).as_ref());
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if !so_far.allows(piece(i as u32).as_ref()) {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Whether `g` is a grammar the constrained decoder enforces: the token-id union
/// `root ::= id(N) | ...` ([`parse_id_union`]) or the single literal `root ::= "..."`
/// ([`parse_literal_root`]). Anything else (full GBNF is out of scope) would decode
/// unconstrained, so a host refuses it up front instead of silently sampling freely.
pub fn grammar_supported(g: &str) -> bool {
    parse_id_union(g).is_some() || parse_literal_root(g).is_some()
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

/// `root ::= "hello"` — one character-literal, parsed as the JSON string it is: the
/// escapes `\"`, `\\`, `\n`, `\r`, `\t` and `\uXXXX` decode to their bytes. Only
/// whitespace may follow the closing quote: an alternative (`"a" | "b"`), trailing junk
/// or an unterminated string is not one literal and must never be enforced as its
/// first one.
pub(super) fn parse_literal_root(g: &str) -> Option<String> {
    let rest = strip_root(g)?;
    serde_json::from_str(rest.trim_end()).ok()
}

fn strip_root(g: &str) -> Option<&str> {
    let s = g.trim();
    let rest = s.strip_prefix("root")?.trim();
    Some(rest.strip_prefix("::=")?.trim())
}
