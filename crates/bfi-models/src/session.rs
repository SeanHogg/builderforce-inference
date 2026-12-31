//! One sequence on a host-tensor [`Model`]: the model plus its [`SeqState`], with
//! operations to append tokens with or without logits and rewind to a cached prefix.
//!
//! This is what `BfiEngine`'s CPU backend drives (`bfi-web` and `bfi-node`): the
//! SAME `Model` / `Backend` path the native `bfi` runs, sized to a KV budget instead of
//! the trained context. The GPU-resident twin is `Qwen3Resident`.

use anyhow::{ensure, Result};

use crate::arch::Model;
use crate::moe::StopCheck;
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
    /// `model` with an empty sequence, which gets its memory as it grows; an error when what it
    /// starts with cannot be had.
    pub fn try_new(model: Box<dyn Model>, params: u64) -> Result<Self> {
        let state = model.start_state(0)?;
        Ok(Self { model, state, params })
    }

    pub fn architecture(&self) -> &'static str {
        self.model.architecture()
    }
    /// The most tokens a sequence can have.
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
    /// Let `check` end the passes of this sequence ([`Model::stop_when`]).
    pub fn stop_when(&self, check: Option<StopCheck>) {
        self.model.stop_when(check);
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
    /// layout).
    pub fn set_state(&mut self, state: SeqState) {
        self.state = state;
    }

    /// Keep only the first `n` cached tokens. A KV cache rewinds by moving its fill
    /// mark (rows past it are overwritten); a recurrent state cannot, so a model with
    /// recurrent layers restarts from empty when asked to rewind at all.
    pub fn rewind(&mut self, n: usize) {
        self.state.rewind_or_clear(n);
    }

    /// Reserve remaining rows after the initial prompt capacity fills. A short
    /// reply can use the same rows. Longer replies keep the normal growth policy.
    pub fn reserve_prompt_tail(&mut self, tokens: usize) -> Result<()> {
        const DECODE_HEADROOM: usize = 16;
        let ctx = self.n_ctx();
        let held = self.state.n;
        ensure!(held <= tokens, "prompt shorter than the cached rows");
        ensure!(tokens <= ctx, "{CONTEXT_EXCEEDED}: {tokens} prompt tokens > {ctx} context");
        self.state.make_room(tokens - held, ctx.min(tokens.saturating_add(DECODE_HEADROOM)))
    }

    /// Append a leading prompt group and discard its output, which is not computed where the
    /// model can do without. The final group still needs [`Self::forward`] for the next-token
    /// logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        let pos = self.checked_positions(tokens)?;
        crate::passes::advance(self.model.as_ref(), tokens, &pos, &mut self.state)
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

    /// The most tokens [`Self::embed`] computes in one pass, which bounds the rows a pass holds.
    /// Long enough for every thread to have rows of its own. Not measured.
    pub const EMBED_PASS_TOKENS: usize = 128;

    /// One embedding for `tokens` (the recipe in [`crate::embed_ids`]) on an EMPTY sequence —
    /// the cache is rewound first, so a chat's cached prefix is never part of the vector.
    /// Whatever sequence was cached is gone afterwards: a chat's `begin` re-establishes its
    /// own (restore or reset) before it feeds anything. Same capacity errors as
    /// [`Self::forward`].
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.rewind(0);
        self.checked_positions(tokens)?;
        crate::embed::embed_in_passes(self.model.as_ref(), tokens, &mut self.state, Self::EMBED_PASS_TOKENS, |_, _| ())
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
    use std::sync::Arc;

    use bfi_gguf::GgufFile;

    use super::{prompt_groups, Session};
    use crate::test_fixtures::bonsai_toy_f32_of;
    use crate::test_recording::Recording;

    #[test]
    fn regression_a_long_input_is_embedded_in_passes_with_the_same_bits() {
        // regression: the whole input was one pass, whose rows no memory check counted.
        let (file, backend) = (GgufFile::from_bytes("long.gguf", bonsai_toy_f32_of(512)).unwrap(), Arc::new(Recording::new()));
        let mut session = Session::try_new(crate::load_model(&file, backend.clone()).unwrap(), 0).unwrap();
        let ids: Vec<u32> = (0..2 * Session::EMBED_PASS_TOKENS as u32 + 40).map(|i| i % 16).collect();
        session.embed(&ids[..Session::EMBED_PASS_TOKENS]).unwrap();
        let one_pass = backend.take().len();
        let got = session.embed(&ids).unwrap();
        let ops = backend.take().len();
        assert!(ops > 2 * one_pass, "{ops} operations, {one_pass} in one pass");

        let model = crate::load_model(&file, Arc::new(bfi_core::CpuBackend)).unwrap();
        let mut state = model.new_state(512).unwrap();
        assert_eq!(got, crate::embed_ids(model.as_ref(), &ids, &mut state).unwrap());
    }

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
