//! [`ChatTurn`]: one assistant turn's per-token state (sampling, stop strings,
//! tool-call detection, chunk JSON).

use std::borrow::Cow;

use serde_json::{json, Value};

use super::holdback::Holdback;
use super::stream_text::StreamText;
use super::{
    chunk_value, completion_value, mark_folded, tool_calls_value, usage_value, usage_value_cached,
    ChatPlan, Finish,
};
use crate::engine::{judge, Verdict};
use crate::prompt_error::PromptError;
use crate::sample::{constrains, masked_next, target, ReplyPrefix, Rng, SampleParams};
use crate::tokenize::Tokenizer;
use crate::tools::{OfferedTools, ParsedToolCall, ToolCallWatch};

/// What the caller does after [`ChatTurn::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Feed this token to the model, then call `step` with its logits.
    Feed(u32),
    /// The turn is over; read [`ChatTurn::completion_json`].
    Done,
}

/// One assistant turn: sampling, stop strings, tool-call detection, chunk JSON.
pub struct ChatTurn {
    id: String,
    created: u64,
    model: String,
    params: SampleParams,
    stop: Vec<String>,
    tools_on: bool,
    /// [`ChatPlan::tools`].
    tools: OfferedTools,
    stream: bool,
    include_usage: bool,
    /// [`ChatPlan::folded`].
    folded: bool,
    prompt_tokens: usize,
    /// Prompt tokens a prefix cache served (`None` = the host does not report it).
    cached_tokens: Option<usize>,
    max_tokens: usize,
    history: Vec<u32>,
    generated: Vec<u32>,
    /// Decoded `generated`, grown one token at a time (never re-decoded).
    text: StreamText,
    /// Finds the token of `text` that completes a tool call.
    watch: ToolCallWatch,
    /// Follows the reply to where its constraint is complete (`None` = its text has none).
    constraint: Option<ReplyPrefix>,
    holdback: Holdback,
    /// Longest stop string (bytes): how far back a new token can complete one.
    max_stop_len: usize,
    emitted: usize,
    sent_role: bool,
    finish: Option<Finish>,
    tool_calls: Option<Vec<ParsedToolCall>>,
    /// The turn's one generator: every draw moves it on.
    rng: Rng,
}

impl ChatTurn {
    /// `prompt_ids` are what the model has been (or will be) fed; `n_ctx` is the
    /// KV capacity. Errors with a `context_exceeded:` message when the prompt
    /// leaves no room to generate.
    pub fn new(plan: &ChatPlan, prompt_ids: &[u32], n_ctx: usize, id: String, created: u64) -> Result<Self, String> {
        let max_tokens = plan.params.token_budget(prompt_ids.len(), n_ctx).map_err(|e| e.to_string())?;
        Ok(Self {
            id,
            created,
            model: plan.model.clone(),
            params: plan.params.clone(),
            stop: plan.stop.clone(),
            max_stop_len: plan.stop.iter().map(String::len).max().unwrap_or(0),
            tools_on: plan.tools_on,
            tools: plan.tools.clone(),
            stream: plan.stream,
            include_usage: plan.include_usage,
            folded: plan.folded,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: None,
            max_tokens,
            history: prompt_ids.to_vec(),
            generated: Vec::new(),
            text: StreamText::default(),
            watch: ToolCallWatch::default(),
            constraint: ReplyPrefix::new(&plan.params),
            holdback: Holdback::default(),
            emitted: 0,
            sent_role: false,
            finish: None,
            tool_calls: None,
            rng: Rng(plan.params.seed),
        })
    }

    /// Report how many prompt tokens a prefix cache served: `usage.prompt_tokens_details.
    /// cached_tokens` in the completion and the final usage chunk.
    pub fn set_cached_tokens(&mut self, n: usize) {
        self.cached_tokens = Some(n);
    }

    fn usage(&self) -> Value {
        match self.cached_tokens {
            Some(c) => usage_value_cached(self.prompt_tokens, self.generated.len(), c),
            None => usage_value(self.prompt_tokens, self.generated.len()),
        }
    }

    /// Whether [`ChatTurn::step`] needs every token's decoded piece (constrained decode).
    pub fn needs_pieces(&self) -> bool {
        constrains(&self.params)
    }

    /// Decide the next token from the logits of the last fed token. Returns the
    /// next action and the chunk JSON strings to emit (empty unless streaming).
    /// `pieces` is [`crate::token_pieces`], required when [`Self::needs_pieces`]. Fails when
    /// the request's constraint allows no token.
    pub fn step(&mut self, logits: &[f32], tok: &Tokenizer, pieces: &[String]) -> Result<(Step, Vec<String>), PromptError> {
        if self.finish.is_some() {
            return Ok((Step::Done, Vec::new()));
        }
        // An empty literal is said before any token is.
        if self.complete() {
            return Ok((Step::Done, self.stop_now()));
        }
        let masked = self.masked(logits, tok, pieces)?;
        let next = target(&masked, &self.history, &self.params).pick(&mut self.rng);
        Ok(self.accept_token(next, tok))
    }

    /// Whether the reply is all its constraint asks for.
    fn complete(&self) -> bool {
        self.constraint.as_ref().is_some_and(ReplyPrefix::complete)
    }

    /// `logits` with the output constraint (grammar / JSON / tool call) applied.
    fn masked<'a>(&self, logits: &'a [f32], tok: &Tokenizer, pieces: &[String]) -> Result<Cow<'a, [f32]>, PromptError> {
        masked_next(logits, &self.generated, &self.params, tok, || pieces)
    }

    /// Speculative decoding: judge the draft model's token `draft` against the distribution
    /// [`Self::step`] would sample from `logits` (the same constraint, penalties, temperature
    /// and top-k / top-p / min-p). Greedy: accepted iff it is the argmax. Sampling: the
    /// standard rejection rule for a deterministic draft — accepted with probability
    /// p(draft), else the replacement is drawn from p with `draft` removed — so the emitted
    /// token is distributed exactly as the target's own sample. Feed the token to
    /// [`Self::accept_token`] (`draft` on `Accept`, the replacement on `Reject`).
    pub fn judge_draft(&mut self, logits: &[f32], tok: &Tokenizer, pieces: &[String], draft: u32) -> Result<Verdict, PromptError> {
        let masked = self.masked(logits, tok, pieces)?;
        let (u, u2) = (self.rng.f32(), self.rng.f32());
        Ok(judge(&target(&masked, &self.history, &self.params), draft, u, u2))
    }

    /// Take `next` as this turn's next token — what [`Self::step`] does once it has sampled
    /// one: end-of-turn, tool calls, stop strings, a complete constrained reply, the length
    /// cap and the chunks to emit.
    pub fn accept_token(&mut self, next: u32, tok: &Tokenizer) -> (Step, Vec<String>) {
        if self.finish.is_some() {
            return (Step::Done, Vec::new());
        }
        let mut feed = None;
        if tok.is_end(next) {
            self.finish = Some(Finish::Stop);
        } else {
            self.generated.push(next);
            self.history.push(next);
            let changed_from = self.text.push(tok, next);
            if let Some(constraint) = &mut self.constraint {
                constraint.push(&tok.decode(&[next]).unwrap_or_default());
            }
            if self.tools_on {
                if let Some(calls) = self.watch.poll(&self.text, changed_from, &self.tools) {
                    self.tool_calls = Some(calls);
                    self.finish = Some(Finish::ToolCalls);
                }
            }
            if self.finish.is_none() {
                if let Some(at) = self.first_stop(changed_from) {
                    self.text.truncate(at);
                    self.finish = Some(Finish::Stop);
                } else if self.complete() {
                    self.finish = Some(Finish::Stop);
                } else if self.generated.len() >= self.max_tokens {
                    self.finish = Some(Finish::Length);
                } else {
                    feed = Some(next);
                }
            }
        }
        let chunks = self.drain_chunks();
        match feed {
            Some(t) => (Step::Feed(t), chunks),
            None => (Step::Done, chunks),
        }
    }

    /// End the turn early (abort / host error) with `finish_reason: stop`.
    pub fn stop_now(&mut self) -> Vec<String> {
        if self.finish.is_none() {
            self.finish = Some(Finish::Stop);
        }
        self.drain_chunks()
    }

    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }
    pub fn text(&self) -> &str {
        self.text.as_str()
    }

    /// The final `chat.completion` JSON (`usage`, `finish_reason`, `tool_calls`).
    pub fn completion_json(&self) -> String {
        let finish = self.finish.unwrap_or(Finish::Stop);
        let content = if self.tool_calls.is_some() { None } else { Some(self.text()) };
        let mut completion = completion_value(
            &self.id,
            self.created,
            &self.model,
            content,
            self.tool_calls.as_deref(),
            finish.as_str(),
            self.usage(),
        );
        mark_folded(&mut completion, self.folded);
        completion.to_string()
    }

    /// Earliest stop-string match. Only text from `changed_from` (where this
    /// token's bytes landed) back by the longest stop string can hold a new
    /// match: anything earlier was already searched on a previous token.
    fn first_stop(&self, changed_from: usize) -> Option<usize> {
        if self.stop.is_empty() {
            return None;
        }
        let text = self.text();
        let from = text.floor_char_boundary(changed_from.saturating_sub(self.max_stop_len));
        let window = &text[from..];
        self.stop.iter().filter_map(|s| window.find(s.as_str())).min().map(|at| from + at)
    }

    fn drain_chunks(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let end = self.holdback.streamable_end(&self.text, &self.stop, self.tools_on, self.finish.is_some());
        let end = end.max(self.emitted);
        if end > self.emitted && self.tool_calls.is_none() {
            let delta = self.text()[self.emitted..end].to_string();
            if self.stream {
                out.push(self.content_chunk(&delta));
            }
            self.emitted = end;
        }
        if let Some(finish) = self.finish {
            if self.stream {
                if let Some(calls) = &self.tool_calls {
                    let mut delta = json!({ "tool_calls": tool_calls_value(calls) });
                    if !self.sent_role {
                        delta["role"] = Value::from("assistant");
                        self.sent_role = true;
                    }
                    out.push(chunk_value(&self.id, self.created, &self.model, delta, None).to_string());
                } else if self.emitted < self.text().len() {
                    // Held text that never became a tool call.
                    let rest = self.text()[self.emitted..].to_string();
                    out.push(self.content_chunk(&rest));
                }
                let mut last = chunk_value(&self.id, self.created, &self.model, json!({}), Some(finish.as_str()));
                mark_folded(&mut last, self.folded);
                out.push(last.to_string());
                if self.include_usage {
                    let mut usage = json!({
                        "id": self.id,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model,
                        "choices": [],
                        "usage": self.usage()
                    });
                    mark_folded(&mut usage, self.folded);
                    out.push(usage.to_string());
                }
            }
            self.emitted = self.text().len();
        }
        out
    }

    fn content_chunk(&mut self, delta: &str) -> String {
        let mut d = json!({ "content": delta });
        if !self.sent_role {
            d["role"] = Value::from("assistant");
            self.sent_role = true;
        }
        chunk_value(&self.id, self.created, &self.model, d, None).to_string()
    }
}

/// Longest suffix of `text` that is a proper prefix of any marker (bytes).
pub(super) fn partial_marker_suffix(text: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for m in markers {
        for (i, _) in m.char_indices().skip(1) {
            let prefix = &m[..i];
            if i > best && text.ends_with(prefix) {
                best = i;
            }
        }
    }
    best
}
