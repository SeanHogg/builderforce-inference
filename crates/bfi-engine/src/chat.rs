//! `BfiEngine.chat`: one OpenAI `chat.completions` request on the loaded model.
//!
//! Request parsing, prompt rendering (GGUF chat template, tools), sampling, stop
//! strings, tool-call detection and chunk JSON all come from `bfi_runtime::openai`; this
//! loop only drives the backend ([`Runner`]): feed the prompt, await each step's logits,
//! step the turn, emit its chunks. Long prompts are fed in groups of
//! [`Runner::prefill_group`] tokens with a yield between groups, so an abort lands
//! mid-prompt on either backend.

use std::sync::Arc;

use bfi_prefix::PrefixCache;
use bfi_runtime::openai::{ChatRequest, ChatTurn};

use self::decode::{decode, Generated};
use crate::errors::{classify, error, EngineError, Kind};
use crate::host::Host;
use crate::loader::Loaded;
use crate::runner::Runner;

mod decode;
mod speculative;

pub(crate) use self::speculative::MAX_DRAFT_LEN;

/// Run one request. `on_chunk` receives each chunk JSON (when `stream: true`); `stop` is
/// polled before every step (the host's abort, `unload`, a lost device). Resolves with
/// the final completion JSON (`usage`, `finish_reason`, `tool_calls`). What the prefix cache
/// had no memory for is in the result, or in the message of an error that came after it was
/// asked: a request refused before that says nothing of an earlier turn's.
pub async fn chat(
    loaded: &mut Loaded,
    request_json: &str,
    host: &impl Host,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), EngineError>,
    stop: &dyn Fn() -> bool,
) -> Result<String, EngineError> {
    let req = ChatRequest::from_json(request_json).map_err(|e| error(Kind::InvalidRequest, e))?;
    let plan = req
        .plan(loaded.tokenizer.model_chat_template())
        .map_err(|e| error(Kind::InvalidRequest, e))?;
    loaded.template_warning.report(plan.template_warning.clone(), |why| host.warn(why));
    let ids = loaded
        .tokenizer
        .encode(&plan.prompt, true)
        .map_err(|e| classify(Kind::Engine, &e.context("tokenize")))?;
    if ids.is_empty() {
        return Err(error(Kind::InvalidRequest, "the rendered prompt is empty"));
    }
    let created = host.now_secs();
    let turn = ChatTurn::new(
        &plan,
        &ids,
        loaded.model.n_ctx(),
        format!("chatcmpl-bfi-{created}"),
        created,
    )
    .map_err(|e| error(Kind::ContextExceeded, e))?;
    let answered = answer(loaded, turn, ids, speculative::draft_len(req.speculative.as_ref()), host, on_chunk, stop).await;
    if answered.as_ref().is_err_and(|e| e.kind == Kind::Aborted) {
        return answered; // The bare word is contract: the next turn's result says it.
    }
    let Some(why) = loaded.prefix.take_refusal() else { return answered };
    match answered {
        Ok(completion) => Ok(with_field(&completion, "prefixCacheError", why.into())),
        Err(e) => Err(e.noting(why)),
    }
}

/// [`chat`] from the prefix cache on: `turn` over the prompt `ids`.
async fn answer(
    loaded: &mut Loaded,
    mut turn: ChatTurn,
    ids: Vec<u32>,
    draft_len: Option<usize>,
    host: &impl Host,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), EngineError>,
    stop: &dyn Fn() -> bool,
) -> Result<String, EngineError> {
    let pieces: Arc<Vec<String>> = if turn.needs_pieces() {
        loaded.pieces()
    } else {
        Arc::new(Vec::new())
    };

    let Prefilled { reused, logits } = begin(&mut loaded.model, &mut loaded.prefix, loaded.live.take(), &ids, host, stop).await?;
    turn.set_cached_tokens(reused);
    // `held`: every token the backend holds, in order — the prompt, then each fed token.
    let Generated { held, logits, speculative } = decode(
        &mut loaded.model,
        loaded.draft.as_mut().map(|d| &mut d.model),
        draft_len,
        &loaded.tokenizer,
        &pieces,
        &mut turn,
        ids,
        logits,
        host,
        on_chunk,
        stop,
    )
    .await?;
    debug_assert_eq!(held.len(), loaded.model.n_past());
    // The finished sequence (prompt + reply): a rewindable entry also serves any shorter
    // prefix of it, and it supersedes the prompt entry cached above.
    if loaded.prefix.fits(loaded.model.snapshot_bytes(held.len())) {
        let previous = loaded.prefix.last_snapshot_id();
        if let Err(e) = loaded.model.snapshot(&mut loaded.prefix, &held, &logits).await {
            if e.kind == Kind::WebgpuUnavailable {
                return Err(e);
            }
            // The answer is whole without it.
            loaded.model.discard_failed_work();
            loaded.prefix.note_refusal(format!("{} tokens could not be cached: {e}", held.len()));
        } else {
            loaded.live = loaded.prefix.last_snapshot_id().filter(|id| Some(*id) != previous);
        }
    }
    let completion = with_reuse(&turn.completion_json(), reused);
    Ok(match &speculative {
        Some(report) => report.apply(&completion),
        None => completion,
    })
}

/// Where a request resumed: the prompt tokens served from the prefix cache, and the
/// logits of the prompt's last token.
struct Prefilled {
    reused: usize,
    logits: Vec<f32>,
}

/// Bring `model` to the end of `ids` and return its last token's logits, resuming from
/// the longest prefix `prefix` holds (rewound for KV-only models; recurrent models only
/// resume at an entry's exact end — [`PrefixCache`] knows which) and feeding the rest. A
/// miss starts from an empty sequence. At least the last prompt token is always fed
/// unless an entry ends exactly there (then its cached logits are used).
async fn begin(
    model: &mut Runner,
    prefix: &mut PrefixCache,
    live: Option<u64>,
    ids: &[u32],
    host: &impl Host,
    stop: &dyn Fn() -> bool,
) -> Result<Prefilled, EngineError> {
    // Lookup still checks the actual tokens. Only the untouched last completion
    // can skip rebuilding CPU rows or uploading them back to the GPU.
    let hit = prefix.lookup(ids);
    let resident = hit.filter(|h| Some(h.id) == live).and_then(|h| {
        prefix.resume_live(h, model.n_past(), ids.len()).map(|logits| (h.restore, logits))
    });
    let (mut reused, cached_logits) = if let Some((n, logits)) = resident {
        if n < model.n_past() {
            model.rewind(n);
        }
        (n, logits)
    } else if let Some((h, (state, logits))) = hit.and_then(|h| prefix.restore(h).map(|r| (h, r))) {
        model.restore(state).await?;
        (h.restore, logits.filter(|_| h.restore == ids.len()).map(|l| l.values))
    } else {
        model.reset();
        (0, None)
    };
    if reused == ids.len() && cached_logits.is_none() {
        // Unreachable by the cache's contract; start over rather than forward nothing.
        model.reset();
        reused = 0;
    }
    let logits = match cached_logits {
        Some(l) => l,
        None => prefill_turn(model, prefix, ids, reused, host, stop).await?,
    };
    // Cache the prompt state too (the native engine does), so an aborted or regenerated
    // request and a recurrent model — which only resumes at an entry's end — can reuse
    // it. Only where that is a host memcpy: on the GPU it is a readback, and the
    // completion entry supersedes it anyway.
    if reused < ids.len() && model.cheap_snapshot() {
        model.snapshot(prefix, ids, &logits).await?;
    }
    Ok(Prefilled { reused, logits })
}

/// A chat template can change the assistant preamble when a reply becomes
/// history. Keep a complete recurrent checkpoint before that suffix. Split on
/// an existing group boundary so token grouping is identical to cold prefill.
async fn prefill_turn(
    model: &mut Runner,
    prefix: &mut PrefixCache,
    ids: &[u32],
    reused: usize,
    host: &impl Host,
    stop: &dyn Fn() -> bool,
) -> Result<Vec<f32>, EngineError> {
    const TAIL: usize = 32;
    let group = model.prefill_group();
    let lead = (ids.len() - reused).saturating_sub(TAIL) / group * group;
    // Even an empty recurrent sequence has fixed state. Avoid the extra
    // vocabulary projection when that lower bound already exceeds spare room.
    let room = |model: &Runner| match model {
        Runner::Cpu(s, ..) => prefix.spare_checkpoint(s.state(), s.n_vocab()),
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => false,
    };
    if lead < bfi_prefix::BLOCK || !model.is_recurrent() || !room(model) {
        return prefill(model, &ids[reused..], host, stop).await;
    }
    let cut = reused + lead;
    let boundary = prefill(model, &ids[reused..cut], host, stop).await?;
    if room(model) {
        model.snapshot(prefix, &ids[..cut], &boundary).await?;
    }
    drop(boundary);
    host.yield_now().await;
    prefill(model, &ids[cut..], host, stop).await
}

/// Feed `prompt` and return its last token's logits. All but the final group are fed
/// without logits, each followed by a yield; `stop` is checked before every group.
async fn prefill(
    model: &mut Runner,
    prompt: &[u32],
    host: &impl Host,
    stop: &dyn Fn() -> bool,
) -> Result<Vec<f32>, EngineError> {
    let group = model.prefill_group();
    let (lead, last) = bfi_models::prompt_groups(prompt, group);
    let boundary = model.fresh_prompt_boundary();
    let before_group = |model: &mut Runner, fed: usize| {
        if stop() {
            return Err(error(Kind::Aborted, ""));
        }
        if let Some(cut) = boundary {
            if fed == 0 && prompt.len() > model.n_ctx() {
                return Err(error(Kind::ContextExceeded, "prompt exceeds model context"));
            }
            // Use the initial cache first. Early cancellation avoids committing
            // any of the remaining prompt, even when only the final group is left.
            if fed == cut {
                model.reserve_prompt_tail(prompt.len())?;
            }
        }
        Ok(())
    };
    for (index, part) in lead.chunks(group).enumerate() {
        before_group(model, index * group)?;
        model.prefill(part, host).await?;
    }
    before_group(model, lead.len())?;
    model.logits(last, host).await
}

/// The completion JSON plus a top-level `reusedPrefixTokens`: the prompt tokens this call
/// served from the prefix cache (0 on a miss).
fn with_reuse(completion_json: &str, reused: usize) -> String {
    with_field(completion_json, "reusedPrefixTokens", reused.into())
}

/// The completion JSON plus the top-level field `name`.
fn with_field(completion_json: &str, name: &str, value: serde_json::Value) -> String {
    match serde_json::from_str::<serde_json::Value>(completion_json) {
        Ok(mut v) => {
            v[name] = value;
            v.to_string()
        }
        Err(_) => completion_json.to_string(),
    }
}

#[cfg(test)]
mod tests;
