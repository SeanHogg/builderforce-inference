//! Which tokens end an answer, as ids, found once when the vocabulary is loaded.

use std::collections::HashMap;

use super::meta::{CONTROL_TOKEN_TYPE, USER_DEFINED_TOKEN_TYPE};

const MARKER: &[i64] = &[CONTROL_TOKEN_TYPE, USER_DEFINED_TOKEN_TYPE];

/// Pieces that end a turn whether or not the metadata names them (Phi-3's EOS is
/// `<|endoftext|>` and Gemma's `<eos>`, but their turns end with `<|end|>` and
/// `<end_of_turn>`), each with the token types it may have.
const END_PIECES: &[(&str, &[i64])] = &[
    ("<|im_end|>", MARKER),
    ("<|endoftext|>", MARKER),
    ("<|end_of_text|>", MARKER),
    ("<|eot_id|>", MARKER),
    ("<|eom_id|>", MARKER),
    ("<|end|>", MARKER),
    ("<end_of_turn>", MARKER),
    // Gemma's user-defined `</s>` is the HTML tag that closes struck-through text.
    ("</s>", &[CONTROL_TOKEN_TYPE]),
];

/// The ids that end an answer.
#[derive(Debug, Clone, Default)]
pub(crate) struct EndTokens(Vec<u32>);

impl EndTokens {
    /// `named` are the ids the metadata gives. `types` is each token's type, `None` for a
    /// vocabulary without types, where a piece counts by its text alone.
    pub(super) fn new(vocab: &HashMap<String, u32>, types: Option<&[i64]>, named: impl IntoIterator<Item = u32>) -> Self {
        let mut ids: Vec<u32> = named.into_iter().collect();
        for (piece, allowed) in END_PIECES {
            let Some(&id) = vocab.get(*piece) else { continue };
            let counts = types.is_none_or(|types| types.get(id as usize).is_some_and(|t| allowed.contains(t)));
            if counts && !ids.contains(&id) {
                ids.push(id);
            }
        }
        Self(ids)
    }

    pub(crate) fn contains(&self, id: u32) -> bool {
        self.0.contains(&id)
    }
}
