//! Prefill: encode a prompt and bring its state up, resuming from the prefix cache
//! where an entry covers part of it.

use anyhow::Result;
use bfi_models::{in_passes, Logits, SeqState, Snapshot};

use super::lookup::LookupIndex;
use super::tool_stop::ToolStop;
use super::{Engine, GenSlot};
use crate::expert_memory::PLANNED_CONTEXT;
use crate::openai::Finish;
use crate::sample::{ReplyPrefix, Rng, SampleParams};

impl Engine {
    /// Say on stderr what had no memory where the request goes on, and what follows from it.
    pub(super) fn report_refusal(&mut self, so: &str) {
        if let Some(why) = self.prefix_cache.take_refusal() {
            eprintln!("bfi: {why}{so}");
        }
    }

    /// Encode and prefill `prompt`; `share` caches the prompt state right away for other
    /// sequences of the same batch.
    pub(super) fn prefill(&mut self, prompt: &str, params: &SampleParams, share: bool) -> Result<GenSlot> {
        let ids = self.tokenizer.encode(prompt, true)?;
        self.prefill_ids(ids, params, share)
    }

    pub(super) fn prefill_ids(&mut self, ids: Vec<u32>, params: &SampleParams, share: bool) -> Result<GenSlot> {
        self.prefill_beside(ids, params, share, 0)
    }

    /// The most tokens of a prompt that one pass computes. A model on a GPU cuts a prompt itself,
    /// to what its driver can take, and holds none of the rows in the host's memory.
    pub(super) fn pass_tokens(&self) -> usize {
        if self.is_on_gpu() { usize::MAX } else { PLANNED_CONTEXT }
    }

    /// The logits after `rest`, what of a prompt `state` does not hold yet, while other sequences
    /// keep `beside` tokens.
    fn compute(&mut self, rest: &[u32], state: &mut SeqState, beside: usize) -> Result<Logits> {
        self.prefix_cache.note_forward(rest.len());
        let (engine, model) = (&*self, self.model.as_ref());
        in_passes(
            model,
            rest,
            state,
            engine.pass_tokens(),
            |kept, pass| engine.leave_room(beside + kept, pass),
            |tokens, pos, state| model.forward(tokens, pos, state),
        )
    }

    /// [`Self::prefill_ids`] while other sequences keep `beside` tokens.
    pub(super) fn prefill_beside(&mut self, ids: Vec<u32>, params: &SampleParams, share: bool, beside: usize) -> Result<GenSlot> {
        let prompt_len = ids.len();
        let max_tokens = params.token_budget(prompt_len, self.model.n_ctx())?;
        let all_ids = ids.clone();
        let constraint = ReplyPrefix::new(params);

        let hit = self.prefix_cache.lookup(&ids);
        let restored = hit.and_then(|h| self.prefix_cache.restore(h).map(|r| (h, r)));
        let (state, logits, cached) = match restored {
            Some((h, (state, Some(logits)))) if h.restore == ids.len() => {
                self.leave_room(beside + prompt_len, 0);
                (state, logits, h.matched)
            }
            Some((h, (mut state, _))) => {
                let logits = self.compute(&ids[h.restore..], &mut state, beside)?;
                (state, logits, h.matched)
            }
            None => {
                // For the first pass. The next ones make their own room, each once the experts
                // that are read from disk have left it.
                let state = self.model.start_state(prompt_len.min(self.pass_tokens()));
                self.report_refusal(if state.is_ok() { "; the whole prompt is computed" } else { "" });
                let mut state = state?;
                let logits = self.compute(&ids, &mut state, beside)?;
                (state, logits, 0)
            }
        };

        // The finished sequence is cached, without a copy, in `finish`; for a KV-only state
        // that entry also serves this prompt by rewinding, so copying the prompt state now
        // would only add its copy to the time to first token. It is copied when a
        // concurrent sequence of the same batch could reuse it (`share`), or when the state
        // cannot rewind (the completion entry would not serve the prompt), unless an entry
        // already covers the whole prompt.
        let cached_now = cached < ids.len() && (share || !state.is_rewindable());
        if cached_now {
            self.prefix_cache.insert_copy(&ids, &state, &logits);
            self.report_refusal("");
        }
        // Kept for `finish_after`, which caches the prompt when the decode fails. The copy
        // costs about 40 us for a 151,936-token vocabulary (measured: 40.8-44.0 us per clone
        // of 593 KiB, release, this machine), under 0.1 % of the fastest TTFT measured here
        // (54 ms over HTTP), so it is not deferred to the failing step. A state on a device is
        // not kept: after a failure there it is given back, not read.
        let on_host = state.caps().snapshot == Snapshot::Host;
        let prompt_logits = (on_host && cached < ids.len() && !cached_now).then(|| logits.clone());

        Ok(GenSlot {
            all_ids,
            prompt_len,
            state,
            logits,
            // An empty literal is said before any token is.
            done: constraint.as_ref().is_some_and(ReplyPrefix::complete),
            finish: Finish::Stop,
            constraint,
            max_tokens,
            pending: None,
            prompt_logits,
            tool_stop: ToolStop::new(params),
            lookup: LookupIndex::default(),
            undrafted: false,
            rng: Rng(params.seed),
        })
    }
}
