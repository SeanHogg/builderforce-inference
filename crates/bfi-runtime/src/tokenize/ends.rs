//! Which tokens end an answer, as ids, found once when the vocabulary is loaded.

use std::collections::HashMap;
use std::sync::Arc;

use super::meta::CONTROL_TOKEN_TYPE;

/// Pieces that end a turn whether or not the metadata names them (Phi-3's EOS is
/// `<|endoftext|>` and Gemma's `<eos>`, but their turns end with `<|end|>` and
/// `<end_of_turn>`), each with the token type it must have, if any. One token spelled as a
/// marker is one whatever a file types it as: llama.cpp takes a wrong type for a bug of the
/// file and overrides it (src/llama-vocab.cpp of b13628, "control-looking token"). It does not
/// count `<|end|>` where the vocabulary also has `<|call|>` or `<|calls|>`, and `<|return|>` or
/// `<|flush|>` (gpt-oss, Solar Open). bfi loads neither family. The
/// last field: whether it ends one turn of a chat, and not a whole text.
const END_PIECES: &[(&str, Option<i64>, bool)] = &[
    ("<|im_end|>", None, true),
    ("<|endoftext|>", None, false),
    ("<|end_of_text|>", None, false),
    ("<|eot_id|>", None, true),
    ("<|eom_id|>", None, true),
    ("<|end|>", None, true),
    ("<end_of_turn>", None, true),
    // Gemma's user-defined `</s>` is the HTML tag that closes struck-through text.
    ("</s>", Some(CONTROL_TOKEN_TYPE), false),
];

/// Whether `piece` ends a turn of a chat, and not a whole text.
pub(super) fn ends_a_turn(piece: &str) -> bool {
    END_PIECES.iter().any(|(end, _, turn)| *turn && *end == piece)
}

/// The ids that end an answer.
#[derive(Debug, Clone, Default)]
pub(crate) struct EndTokens(Vec<u32>);

impl EndTokens {
    /// `named` are the ids the metadata gives. `types` is each token's type, `None` for a
    /// vocabulary without types, where a piece counts by its text alone.
    pub(super) fn new(vocab: &HashMap<Arc<str>, u32>, types: Option<&[i64]>, named: impl IntoIterator<Item = u32>) -> Self {
        let mut ids: Vec<u32> = named.into_iter().collect();
        for (piece, required, _) in END_PIECES {
            let Some(&id) = vocab.get(*piece) else { continue };
            let counts = required.is_none_or(|ty| types.is_none_or(|types| types.get(id as usize) == Some(&ty)));
            if counts && !ids.contains(&id) {
                ids.push(id);
            }
        }
        Self(ids)
    }

    pub(crate) fn contains(&self, id: u32) -> bool {
        self.0.contains(&id)
    }

    pub(crate) fn ids(&self) -> &[u32] {
        &self.0
    }
}
