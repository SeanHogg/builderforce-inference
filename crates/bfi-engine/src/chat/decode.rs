//! The decode loop of one chat turn: step the turn, emit its chunks, feed the token it
//! chose — plain, or in speculative rounds when the request asked for them and a draft
//! model is loaded.

use bfi_runtime::openai::{ChatTurn, Step};
use bfi_runtime::Tokenizer;

use super::speculative::{Decode, Report, Round, Speculator};
use crate::errors::{error, prompt_error, EngineError, Kind};
use crate::host::Host;
use crate::runner::Runner;

/// Where a decode left the backend.
pub(super) struct Generated {
    /// Every token the target holds, in order.
    pub held: Vec<u32>,
    /// The logits of `held`'s last token.
    pub logits: Vec<f32>,
    /// What speculation did (`None` = the request did not ask for it).
    pub speculative: Option<Report>,
}

/// Drive `turn` to its end from `logits` (the target's, after `held`). `draft_len` is the
/// request's `speculative.draftLen`; `draft` the loaded draft model, if any.
#[allow(clippy::too_many_arguments)]
pub(super) async fn decode<H: Host>(
    target: &mut Runner,
    draft: Option<&mut Runner>,
    draft_len: Option<usize>,
    tok: &Tokenizer,
    pieces: &[String],
    turn: &mut ChatTurn,
    mut held: Vec<u32>,
    mut logits: Vec<f32>,
    host: &H,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), EngineError>,
    stop: &dyn Fn() -> bool,
) -> Result<Generated, EngineError> {
    let (mut spec, mut disabled) = (None, None);
    if let Some(k) = draft_len {
        match Speculator::begin(k, draft, target) {
            Ok(s) => spec = Some(s),
            Err(why) => disabled = Some(why),
        }
    }
    loop {
        if stop() {
            return Err(error(Kind::Aborted, ""));
        }
        if let Some(s) = spec.as_mut() {
            let round = Decode {
                target: &mut *target,
                turn: &mut *turn,
                tok,
                pieces,
                held: &mut held,
                logits: &mut logits,
                host,
                stop,
                on_chunk: &mut *on_chunk,
            };
            match s.round(round).await? {
                Round::Done => break,
                Round::Advanced => continue,
                Round::Skipped => {}
            }
        }
        let (step, chunks) = turn.step(&logits, tok, pieces).map_err(prompt_error)?;
        for c in chunks {
            on_chunk(&c)?;
        }
        match step {
            Step::Feed(token) => {
                logits = target.logits(&[token], host).await?;
                held.push(token);
                if stop() {
                    return Err(error(Kind::Aborted, ""));
                }
            }
            Step::Done => break,
        }
    }
    let speculative = spec.as_ref().map(Speculator::report).or(disabled);
    Ok(Generated { held, logits, speculative })
}
