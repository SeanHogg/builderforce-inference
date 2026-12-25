//! Speculative decoding with a draft model (what `advanced.ts` plans as `draftLen`).
//!
//! Each round the DRAFT model proposes `k` tokens greedily; the TARGET scores them in one
//! batched `forward_each` pass and the turn judges them left to right:
//! - greedy: a draft token is accepted iff it is the target's argmax, so the output is
//!   token-identical to plain decode;
//! - sampling: the standard rejection rule for a deterministic (point-mass) draft —
//!   accept with probability p(draft), else draw the replacement from p with the draft
//!   token removed — so the output distribution is exactly the target's
//!   ([`ChatTurn::judge_draft`], the rule `bfi-runtime`'s native speculative decode uses).
//!
//! The first rejection ends the round; the target's KV is rewound to the accepted length
//! (the same `rewind` a prefix-cache restore uses) and the replacement token is fed. A
//! recurrent-state model cannot rewind, so speculation is disabled for one and reported.

use bfi_runtime::openai::{ChatTurn, Step};
use bfi_runtime::{resync_keep, sample, SampleParams, Tokenizer, Verdict};
use serde_json::{json, Value};

use super::prefill;
use crate::errors::{error, prompt_error, EngineError, Kind};
use crate::host::Host;
use crate::runner::Runner;

/// Most tokens a request may draft per round: a longer draft spends more on rejected
/// positions than it can win back.
pub const MAX_DRAFT_LEN: usize = 16;

/// Why a request that asked for speculation ran without it.
pub const NO_DRAFT_MODEL: &str = "no_draft_model";
pub const RECURRENT_STATE: &str = "recurrent_state";

#[cfg(test)]
thread_local! {
    /// Sequence tokens [`Speculator::propose`] compared or copied to follow the target.
    pub(crate) static FOLLOWED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `speculative: { draftLen }` from a chat request: `Some(k)` for a positive integer `k`
/// (capped at [`MAX_DRAFT_LEN`]); absent, `0`, negative or not a number is today's path.
pub fn draft_len(request: Option<&Value>) -> Option<usize> {
    let n = request?.get("draftLen")?.as_f64()?;
    (n.is_finite() && n >= 1.0).then(|| (n as usize).min(MAX_DRAFT_LEN))
}

/// What a request's speculation did, for the result JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Report {
    /// `proposed` draft tokens were scored; `accepted` of them the target kept.
    Used { proposed: usize, accepted: usize },
    /// Asked for but not run, and why.
    Disabled(&'static str),
}

impl Report {
    /// The completion JSON plus a top-level `speculative: { proposed, accepted }` (or
    /// `speculativeDisabled: <reason>`).
    pub fn apply(&self, completion_json: &str) -> String {
        let Ok(mut v) = serde_json::from_str::<Value>(completion_json) else {
            return completion_json.to_string();
        };
        match self {
            Self::Used { proposed, accepted } => {
                v["speculative"] = json!({ "proposed": proposed, "accepted": accepted });
            }
            Self::Disabled(why) => v["speculativeDisabled"] = (*why).into(),
        }
        v.to_string()
    }
}

/// How a round ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Round {
    /// No room to draft: decode one plain step instead.
    Skipped,
    /// The turn moved on; `held` / `logits` are current.
    Advanced,
    /// The turn finished inside the round.
    Done,
}

/// What a round needs of the running turn.
pub struct Decode<'a, H: Host> {
    pub target: &'a mut Runner,
    pub turn: &'a mut ChatTurn,
    pub tok: &'a Tokenizer,
    pub pieces: &'a [String],
    /// Every token the target holds; `logits` follow its last.
    pub held: &'a mut Vec<u32>,
    pub logits: &'a mut Vec<f32>,
    pub host: &'a H,
    pub stop: &'a dyn Fn() -> bool,
    pub on_chunk: &'a mut dyn FnMut(&str) -> Result<(), EngineError>,
}

/// One request's speculation: the draft model and what it holds.
pub struct Speculator<'a> {
    draft: &'a mut Runner,
    k: usize,
    /// Every token the draft holds (`draft.n_past() == held.len()`); `draft_logits` follow
    /// its last.
    held: Vec<u32>,
    /// How many of `held`'s first tokens were the target's at the last sync. The target's
    /// sequence only grows during a request, so they still are.
    synced: usize,
    draft_logits: Vec<f32>,
    greedy: SampleParams,
    proposed: usize,
    accepted: usize,
}

impl<'a> Speculator<'a> {
    /// Start speculating, or say why not: no draft model loaded, or a model with recurrent
    /// state (target or draft) that cannot roll back a rejected suffix.
    pub fn begin(k: usize, draft: Option<&'a mut Runner>, target: &Runner) -> Result<Self, Report> {
        let Some(draft) = draft else {
            return Err(Report::Disabled(NO_DRAFT_MODEL));
        };
        if target.is_recurrent() || draft.is_recurrent() {
            return Err(Report::Disabled(RECURRENT_STATE));
        }
        draft.reset();
        Ok(Self {
            draft,
            k,
            held: Vec::new(),
            synced: 0,
            draft_logits: Vec::new(),
            greedy: SampleParams { temperature: 0.0, ..SampleParams::default() },
            proposed: 0,
            accepted: 0,
        })
    }

    pub fn report(&self) -> Report {
        Report::Used { proposed: self.proposed, accepted: self.accepted }
    }

    /// Bring the draft to exactly `held` (rewinding past where they diverge, feeding the
    /// rest) and propose `k` greedy tokens after it. `held` extends the last call's, so only
    /// what follows that is compared and copied: O(k) a round, not O(sequence).
    async fn propose(
        &mut self,
        held: &[u32],
        k: usize,
        host: &impl Host,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, EngineError> {
        // From the last synced token, which stands for the prefix `resync_keep` may cut into.
        let base = self.synced.saturating_sub(1);
        debug_assert!(held.len() >= self.synced && self.held[..base] == held[..base], "the target's sequence only grows");
        let keep = base + resync_keep(&self.held[base..], &held[base..]);
        #[cfg(test)]
        FOLLOWED.with(|c| c.set(c.get() + 2 * held.len() - base - keep));
        self.synced = self.synced.min(keep);
        if keep < self.held.len() {
            self.draft.rewind(keep);
            self.held.truncate(keep);
        }
        if keep < held.len() {
            self.draft_logits = prefill(self.draft, &held[keep..], host, stop).await?;
            self.held.extend_from_slice(&held[keep..]);
        }
        self.synced = held.len();
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let token = sample(&self.draft_logits, &[], &self.greedy);
            out.push(token);
            if i + 1 < k {
                if stop() {
                    return Err(error(Kind::Aborted, ""));
                }
                self.draft_logits = self.draft.logits(&[token], host).await?;
                self.held.push(token);
            }
        }
        Ok(out)
    }

    /// One speculative round: draft, verify in one target pass, keep the accepted prefix.
    pub async fn round<H: Host>(&mut self, d: Decode<'_, H>) -> Result<Round, EngineError> {
        let Decode { target, turn, tok, pieces, held, logits, host, stop, on_chunk } = d;
        // The target must keep one position free to feed the token that ends the round.
        let room = target.n_ctx().min(self.draft.n_ctx()).saturating_sub(held.len() + 1);
        let k = self.k.min(room);
        if k == 0 {
            return Ok(Round::Skipped);
        }
        let drafted = self.propose(held, k, host, stop).await?;
        self.proposed += k;

        // scores[i] is the target's distribution for drafted[i]; scores[k] follows them all.
        let mut scores = Vec::with_capacity(k + 1);
        scores.push(std::mem::take(logits));
        scores.extend(target.logits_each(&drafted, host).await?);

        let (mut fed, mut replacement, mut done) = (0, None, false);
        for (i, &d) in drafted.iter().enumerate() {
            let (token, accepted) = match turn.judge_draft(&scores[i], tok, pieces, d).map_err(prompt_error)? {
                Verdict::Accept => (d, true),
                Verdict::Reject(t) => (t, false),
            };
            let (step, chunks) = turn.accept_token(token, tok);
            for c in chunks {
                on_chunk(&c)?;
            }
            self.accepted += usize::from(accepted);
            match step {
                Step::Feed(_) if accepted => fed += 1,
                Step::Feed(t) => {
                    replacement = Some(t);
                    break;
                }
                Step::Done => {
                    done = true;
                    break;
                }
            }
        }

        // Roll the target back to the accepted length, then feed the replacement. When
        // every token was accepted the next plain step samples the bonus token from the
        // last row.
        if fed < k {
            target.rewind(held.len() + fed);
        }
        held.extend_from_slice(&drafted[..fed]);
        *logits = scores.swap_remove(fed);
        if let Some(t) = replacement {
            *logits = target.logits(&[t], host).await?;
            held.push(t);
        }
        Ok(if done { Round::Done } else { Round::Advanced })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_draft_len_parses_the_speculative_request_object() {
        let parse = |v: Value| draft_len(Some(&v));
        assert_eq!(parse(json!({ "draftLen": 4 })), Some(4));
        assert_eq!(parse(json!({ "draftLen": 0 })), None, "0 is today's path");
        assert_eq!(parse(json!({ "draftLen": -3 })), None);
        assert_eq!(parse(json!({ "draftLen": "4" })), None);
        assert_eq!(parse(json!({ "draftLen": 4.9 })), Some(4));
        assert_eq!(parse(json!({ "draftLen": 1000 })), Some(MAX_DRAFT_LEN));
        assert_eq!(parse(json!({})), None);
        assert_eq!(parse(json!(true)), None);
        assert_eq!(draft_len(None), None, "absent = today's path");
    }

    #[test]
    fn regression_report_adds_the_speculative_fields_to_the_result_json() {
        let used: Value = serde_json::from_str(&Report::Used { proposed: 8, accepted: 5 }.apply(r#"{"id":"c"}"#)).unwrap();
        assert_eq!(used["speculative"], json!({ "proposed": 8, "accepted": 5 }));
        assert_eq!(used["id"], "c");
        let off: Value = serde_json::from_str(&Report::Disabled(RECURRENT_STATE).apply("{}")).unwrap();
        assert_eq!(off["speculativeDisabled"], "recurrent_state");
        assert!(off.get("speculative").is_none());
    }
}
