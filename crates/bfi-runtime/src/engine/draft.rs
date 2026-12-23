//! The draft model of draft-model speculative decoding (AI-15).
//!
//! A small model that shares the target's vocabulary proposes `k` greedy tokens; the
//! target scores them in one batched `forward_each` pass ([`super::spec`]). The draft
//! keeps ONE sequence: each proposal first brings it to the caller's context by rewinding
//! to where they agree and feeding the rest, so across decode steps (and across agent
//! turns that resend a shared prefix) it only ever forwards what is new.

use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use bfi_core::Backend;
use bfi_gguf::GgufFile;
use bfi_models::{Model, SeqState};

use crate::sample::{sample, SampleParams};
use crate::tokenize::Tokenizer;

pub(crate) struct DraftModel {
    model: Box<dyn Model>,
    state: SeqState,
    /// Every token `state` holds; `logits` follow the last.
    held: Vec<u32>,
    logits: Vec<f32>,
    eos: Option<u32>,
    /// Tokens drafted per verify pass; 0 keeps the draft loaded but unused.
    pub(crate) k: usize,
}

impl DraftModel {
    /// Load the draft GGUF at `path` for a target with tokenizer `target` and `target_vocab`
    /// logits per row.
    pub(crate) fn load(
        path: &Path,
        k: usize,
        target: &Tokenizer,
        target_vocab: usize,
        backend: Arc<dyn Backend>,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path).with_context(|| format!("draft model {}", path.display()))?;
        let tokenizer = Tokenizer::from_header(gguf.header())?;
        let model = bfi_models::load_model(&gguf, backend)?;
        Self::new(model, &tokenizer, k, target, target_vocab)
            .with_context(|| format!("draft model {}", path.display()))
    }

    /// Refuses a draft whose token ids do not mean what the target's mean (a drafted id is
    /// verified as the target's own), and one with recurrent state (it cannot drop a
    /// rejected proposal).
    pub(crate) fn new(
        model: Box<dyn Model>,
        tokenizer: &Tokenizer,
        k: usize,
        target: &Tokenizer,
        target_vocab: usize,
    ) -> Result<Self> {
        ensure!(
            model.n_vocab() == target_vocab,
            "vocabulary mismatch: the draft has {} logits per token, the target {target_vocab}",
            model.n_vocab()
        );
        ensure!(
            tokenizer.same_vocab(target),
            "vocabulary mismatch: the draft's tokenizer maps token ids to different pieces than the target's"
        );
        let state = SeqState::allocate(&model.state_layout());
        ensure!(
            state.is_rewindable(),
            "draft architecture '{}' has recurrent state and cannot roll back a rejected draft",
            model.architecture()
        );
        Ok(Self { model, state, held: Vec::new(), logits: Vec::new(), eos: tokenizer.eos(), k })
    }

    pub(crate) fn n_ctx(&self) -> usize {
        self.model.n_ctx()
    }

    /// Tokens the draft currently holds (for tests and diagnostics).
    #[cfg(test)]
    pub(crate) fn held(&self) -> &[u32] {
        &self.held
    }

    /// Bring the draft to exactly `ctx`, then propose up to `k` greedy tokens after it
    /// (fewer when it proposes EOS). The caller keeps `ctx.len() + k <= n_ctx`.
    pub(crate) fn propose(&mut self, ctx: &[u32], k: usize) -> Result<Vec<u32>> {
        if k == 0 || ctx.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(ctx.len() + k <= self.n_ctx() + 1, "draft: {} + {k} tokens exceed the draft's context", ctx.len());
        self.sync(ctx)?;
        let greedy = SampleParams { temperature: 0.0, ..SampleParams::default() };
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let t = sample(&self.logits, &[], &greedy);
            out.push(t);
            if Some(t) == self.eos || i + 1 == k {
                break;
            }
            self.feed(&[t])?;
        }
        Ok(out)
    }

    /// Rewind to the longest prefix `held` shares with `ctx`, then forward the rest.
    fn sync(&mut self, ctx: &[u32]) -> Result<()> {
        let mut keep = self.held.iter().zip(ctx).take_while(|(a, b)| a == b).count();
        if keep == ctx.len() && keep < self.held.len() {
            // The logits belong to a longer sequence: recompute the last token's.
            keep -= 1;
        }
        if keep < self.held.len() {
            ensure!(self.state.rewind(keep), "draft: could not rewind to {keep} tokens");
            self.held.truncate(keep);
        }
        if keep < ctx.len() {
            self.feed(&ctx[keep..])?;
        }
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        let n = self.state.n as i32;
        let pos: Vec<i32> = (n..n + tokens.len() as i32).collect();
        self.logits = self.model.forward(tokens, &pos, &mut self.state)?.values;
        self.held.extend_from_slice(tokens);
        Ok(())
    }
}
