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
use bfi_models::{in_passes, Model, Rewind, SeqState};

use crate::draft_sync::{check_draft_vocab, resync_keep};
use crate::expert_memory::PLANNED_CONTEXT;
use crate::sample::{sample, SampleParams};
use crate::tokenize::{EndTokens, Tokenizer};

/// What the draft must match of its target: the vocabulary (tokenizer and logits per
/// row) and the context it serves.
pub(crate) struct DraftTarget<'a> {
    pub(crate) tokenizer: &'a Tokenizer,
    pub(crate) n_vocab: usize,
    pub(crate) n_ctx: usize,
}

pub(crate) struct DraftModel {
    model: Box<dyn Model>,
    state: SeqState,
    /// The context the draft serves: its own, capped at the target's (a draft never
    /// follows a sequence the target cannot hold, so a larger KV would sit unused).
    n_ctx: usize,
    /// Every token `state` holds; `logits` follow the last, and are empty after a pass that failed.
    held: Vec<u32>,
    logits: Vec<f32>,
    /// Bytes of its weights in memory; 0 for one that was not loaded from a file.
    weight_bytes: u64,
    ends: EndTokens,
    /// Tokens drafted per verify pass; 0 keeps the draft loaded but unused.
    pub(crate) k: usize,
}

impl DraftModel {
    /// Load the draft GGUF at `path` for `target`.
    pub(crate) fn load(path: &Path, k: usize, target: DraftTarget<'_>, backend: Arc<dyn Backend>) -> Result<Self> {
        let gguf = GgufFile::open(path).with_context(|| format!("draft model {}", path.display()))?;
        let tokenizer = Tokenizer::from_header(gguf.header())?;
        let model = bfi_models::load_model(&gguf, backend)?;
        let weight_bytes = bfi_models::weight_memory(gguf.header())?;
        let draft = Self::new(model, &tokenizer, k, target).with_context(|| format!("draft model {}", path.display()))?;
        Ok(Self { weight_bytes, ..draft })
    }

    /// Refuses a draft whose token ids do not mean what the target's mean (a drafted id is
    /// verified as the target's own), and one with recurrent state (it cannot drop a
    /// rejected proposal). The KV cache starts small, inside the context both models serve, and
    /// grows with the draft's sequence.
    pub(crate) fn new(model: Box<dyn Model>, tokenizer: &Tokenizer, k: usize, target: DraftTarget<'_>) -> Result<Self> {
        check_draft_vocab(target.tokenizer, target.n_vocab, tokenizer, model.n_vocab())
            .map_err(|m| anyhow::anyhow!("vocabulary mismatch: {m}"))?;
        ensure!(
            model.state_caps().rewind == Rewind::InPlace,
            "draft architecture '{}' has recurrent state and cannot roll back a rejected draft",
            model.architecture()
        );
        let n_ctx = model.n_ctx().min(target.n_ctx).max(1);
        let state = model.new_state(bfi_models::kv_rows(0, n_ctx))?;
        Ok(Self { model, state, n_ctx, held: Vec::new(), logits: Vec::new(), weight_bytes: 0, ends: tokenizer.ends().clone(), k })
    }

    /// Bytes of its weights and of the K/V of the tokens it holds.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.weight_bytes + self.state.snapshot_bytes(self.held.len()) as u64
    }

    /// The context the draft serves: its own, capped at the target's.
    pub(crate) fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Tokens the draft currently holds (for tests and diagnostics).
    #[cfg(test)]
    pub(crate) fn held(&self) -> &[u32] {
        &self.held
    }

    /// The logits it proposes the next token from (tests).
    #[cfg(test)]
    pub(crate) fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Token rows the draft's KV cache was allocated for (tests).
    #[cfg(test)]
    pub(crate) fn kv_rows(&self) -> usize {
        self.state.host().unwrap().k.first().map_or(0, |k| k.shape[0])
    }

    /// Bring the draft to exactly `ctx`, then propose up to `k` greedy tokens after it
    /// (fewer when it proposes an end token). The caller bounds `k` by the room both models have
    /// left (`spec::propose`), so the draft never feeds past its context.
    pub(crate) fn propose(&mut self, ctx: &[u32], k: usize) -> Result<Vec<u32>> {
        if k == 0 || ctx.is_empty() {
            return Ok(Vec::new());
        }
        self.sync(ctx)?;
        let greedy = SampleParams { temperature: 0.0, ..SampleParams::default() };
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let t = sample(&self.logits, &[], &greedy);
            out.push(t);
            if self.ends.contains(t) || i + 1 == k {
                break;
            }
            self.feed(&[t])?;
        }
        Ok(out)
    }

    /// Rewind to the longest prefix `held` shares with `ctx` (not empty), then forward the rest.
    fn sync(&mut self, ctx: &[u32]) -> Result<()> {
        let mut keep = resync_keep(&self.held, ctx);
        if self.logits.is_empty() {
            // A pass failed: at least the last token is forwarded, for its logits.
            keep = keep.min(ctx.len() - 1);
        }
        // The passes before one that failed are in the state, though `held` does not have them.
        if keep < self.state.n {
            ensure!(self.state.rewind(keep), "draft: could not rewind to {keep} tokens");
            self.held.truncate(keep);
        }
        if keep < ctx.len() {
            self.feed(&ctx[keep..])?;
        }
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        let model = self.model.as_ref();
        // The target's experts are not asked for the rows of these passes. Up to the planned context
        // the plan has them: it counts a full pass of the target, which does not run meanwhile.
        // Beyond that they come out of the reserve a load leaves free.
        let fed = in_passes(model, tokens, &mut self.state, PLANNED_CONTEXT, |_, _| (), |tokens, pos, state| {
            model.forward(tokens, pos, state)
        });
        if fed.is_err() {
            // The logits are still those from before `sync` cut the sequence: the next one makes new ones.
            self.logits.clear();
        }
        self.logits = fed?.values;
        self.held.extend_from_slice(tokens);
        Ok(())
    }
}
