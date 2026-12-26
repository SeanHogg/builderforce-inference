//! One sequence being generated, and the rules that end it.

use super::lookup::LookupIndex;
use super::tool_stop::ToolStop;
use super::Engine;
use crate::openai::Finish;
use crate::sample::{ReplyPrefix, Rng};

pub(super) struct GenSlot {
    pub(super) all_ids: Vec<u32>,
    pub(super) prompt_len: usize,
    pub(super) state: bfi_models::SeqState,
    /// Next-token logits after `all_ids[..state.n]`.
    pub(super) logits: bfi_models::Logits,
    pub(super) done: bool,
    pub(super) finish: Finish,
    /// At most the room the prompt left in the context.
    pub(super) max_tokens: usize,
    /// A token already chosen but not yet appended: the first token
    /// [`Engine::generate_with_first`] reported, or the replacement a speculative verify
    /// pass drew for its first rejected draft.
    pub(super) pending: Option<u32>,
    /// The logits after the prompt when nothing caches it until `finish`: the error path
    /// caches the prompt with them ([`Engine::finish_after`]).
    pub(super) prompt_logits: Option<bfi_models::Logits>,
    /// Watches the reply for a completed tool call (`None` = the request has no tools).
    pub(super) tool_stop: Option<ToolStop>,
    /// Follows the reply to where its constraint is complete (`None` = its text has none).
    pub(super) constraint: Option<ReplyPrefix>,
    /// Prompt lookup's index of `all_ids`.
    pub(super) lookup: LookupIndex,
    /// A checkpoint had no memory: the rest of the sequence is decoded without drafts.
    pub(super) undrafted: bool,
    /// The request's one generator: every draw of the sequence moves it on.
    pub(super) rng: Rng,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pushed {
    /// An end token ([`Tokenizer::is_end`]): not appended, slot done.
    Eos,
    /// Appended and the sequence is complete (a tool call or a constrained answer): not
    /// forwarded.
    Stopped,
    Continue,
}

impl Engine {
    /// Of `generated` tokens past `prompt_len`, how many the slot's state never forwarded.
    pub(super) fn unforwarded(slot: &GenSlot) -> usize {
        let generated = slot.all_ids.len().saturating_sub(slot.prompt_len);
        generated - slot.state.n.saturating_sub(slot.prompt_len).min(generated)
    }

    /// Marks the slot done once it has generated `max_tokens`; returns `slot.done`.
    pub(super) fn budget_spent(&self, slot: &mut GenSlot) -> bool {
        if !slot.done && slot.all_ids.len() - slot.prompt_len >= slot.max_tokens {
            slot.done = true;
            slot.finish = Finish::Length;
        }
        slot.done
    }

    /// Append a chosen token under the stop rules. An end token is never appended; the token that
    /// completes a tool call or a constrained answer is, and ends the sequence without being
    /// forwarded.
    pub(super) fn push_token(&self, slot: &mut GenSlot, tok: u32) -> Pushed {
        if self.tokenizer.is_end(tok) {
            slot.done = true;
            return Pushed::Eos;
        }
        slot.all_ids.push(tok);
        let called = slot.tool_stop.as_mut().is_some_and(|t| t.push(&self.tokenizer, tok));
        let complete = slot.constraint.as_mut().is_some_and(|c| {
            c.push(&self.tokenizer.decode(&[tok]).unwrap_or_default());
            c.complete()
        });
        if called || complete {
            slot.done = true;
            return Pushed::Stopped;
        }
        Pushed::Continue
    }
}
