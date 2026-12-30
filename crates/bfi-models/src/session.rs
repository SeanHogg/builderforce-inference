//! One sequence on a host-tensor [`Model`]: the model plus its [`SeqState`], with
//! operations to append tokens with or without logits and rewind to a cached prefix.
//!
//! This is what `BfiEngine`'s CPU backend drives (`bfi-web` and `bfi-node`): the
//! SAME `Model` / `Backend` path the native `bfi` runs, sized to a KV budget instead of
//! the trained context. The GPU-resident twin is `Qwen3Resident`.

use anyhow::{ensure, Result};

use crate::arch::Model;
use crate::state::SeqState;

/// Error text prefix when a request would overrun the allocated KV cache.
/// `bfi-web` maps it to the `context_exceeded:` JS error (both backends).
pub const CONTEXT_EXCEEDED: &str = "context_exceeded";

/// `prompt` cut for feeding `group` tokens at a time: the leading whole groups, whose logits
/// nobody needs, and the last group (the remainder, or a full one), which carries them.
pub fn prompt_groups(prompt: &[u32], group: usize) -> (&[u32], &[u32]) {
    let tail = match prompt.len() % group {
        0 => group,
        rest => rest,
    };
    prompt.split_at(prompt.len() - tail.min(prompt.len()))
}

pub struct Session {
    model: Box<dyn Model>,
    state: SeqState,
    params: u64,
}

impl Session {
    /// Allocate the sequence state the model's layout asks for (its `n_ctx` KV rows); an
    /// error when that memory cannot be had.
    pub fn try_new(model: Box<dyn Model>, params: u64) -> Result<Self> {
        let state = model.new_state(model.n_ctx())?;
        Ok(Self { model, state, params })
    }

    pub fn architecture(&self) -> &'static str {
        self.model.architecture()
    }
    /// Allocated KV capacity.
    pub fn n_ctx(&self) -> usize {
        self.model.n_ctx()
    }
    pub fn n_vocab(&self) -> usize {
        self.model.n_vocab()
    }
    /// Total weight elements in the GGUF.
    pub fn params(&self) -> u64 {
        self.params
    }
    /// Tokens currently in the cache.
    pub fn n_past(&self) -> usize {
        self.state.n
    }

    /// The live sequence state (a prefix cache copies its used rows).
    pub fn state(&self) -> &SeqState {
        &self.state
    }

    /// Replace the sequence with `state` (a prefix-cache restore: same model, so the same
    /// layout and capacity).
    pub fn set_state(&mut self, state: SeqState) {
        self.state = state;
    }

    /// Keep only the first `n` cached tokens. A KV cache rewinds by moving its fill
    /// mark (rows past it are overwritten); a recurrent state cannot, so a model with
    /// recurrent layers restarts from empty when asked to rewind at all.
    pub fn rewind(&mut self, n: usize) {
        self.state.rewind_or_clear(n);
    }

    /// Append a leading prompt group and discard its output. A decoder commits all
    /// sequence state in `hidden`, before the output norm and vocabulary projection.
    /// The final group still needs [`Self::forward`] for the next-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        let pos = self.checked_positions(tokens)?;
        if let Some(decoder) = self.model.decoder() {
            decoder.hidden(tokens, &pos, &mut self.state)?;
        } else {
            self.model.forward(tokens, &pos, &mut self.state)?;
        }
        Ok(())
    }

    /// Append `tokens` and return the last token's logits (`n_vocab` floats). Errors
    /// with [`CONTEXT_EXCEEDED`] when the cache would overflow.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let pos = self.checked_positions(tokens)?;
        Ok(self.model.forward(tokens, &pos, &mut self.state)?.values)
    }

    /// Append `tokens` and return the logits after EVERY one of them (row `i` follows
    /// `tokens[..=i]`), in one `Model::forward_each` pass — what a speculative verify
    /// scores a k-token draft with. Same errors as [`Self::forward`].
    pub fn forward_each(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let pos = self.checked_positions(tokens)?;
        let rows = self.model.forward_each(tokens, &pos, &mut self.state)?;
        Ok(rows.into_iter().map(|l| l.values).collect())
    }

    /// One embedding for `tokens` (the recipe in [`crate::embed_ids`]) on an EMPTY sequence —
    /// the cache is rewound first, so a chat's cached prefix is never part of the vector.
    /// Whatever sequence was cached is gone afterwards: a chat's `begin` re-establishes its
    /// own (restore or reset) before it feeds anything. Same capacity errors as
    /// [`Self::forward`].
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.rewind(0);
        self.checked_positions(tokens)?;
        crate::embed::embed_ids(self.model.as_ref(), tokens, &mut self.state)
    }

    /// The positions `tokens` would occupy, after the capacity and vocab checks.
    fn checked_positions(&self, tokens: &[u32]) -> Result<Vec<i32>> {
        ensure!(!tokens.is_empty(), "forward: empty token list");
        ensure!(
            self.state.n + tokens.len() <= self.n_ctx(),
            "{CONTEXT_EXCEEDED}: {} cached + {} new tokens > {} context",
            self.state.n,
            tokens.len(),
            self.n_ctx()
        );
        let n_vocab = self.n_vocab() as u32;
        if let Some(&bad) = tokens.iter().find(|&&t| t >= n_vocab) {
            anyhow::bail!("token id {bad} >= n_vocab {n_vocab}");
        }
        let start = self.state.n as i32;
        Ok((start..start + tokens.len() as i32).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::prompt_groups;

    #[test]
    fn a_prompt_ends_in_the_group_that_carries_its_logits() {
        let ids: Vec<u32> = (0..9).collect();
        let cut = |n: usize, group| {
            let (lead, last) = prompt_groups(&ids[..n], group);
            assert_eq!([lead, last].concat(), ids[..n]);
            (lead.len(), last.len())
        };
        assert_eq!(cut(9, 4), (8, 1));
        assert_eq!(cut(8, 4), (4, 4), "a full group, not an empty one");
        assert_eq!(cut(3, 4), (0, 3));
        assert_eq!(cut(4, 4), (0, 4));
        assert_eq!(cut(0, 4), (0, 0));
    }
}
