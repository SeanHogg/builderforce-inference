//! One prompt, one completion: the generate entry points, the token/text streams a
//! server sends as tokens are chosen, and the prompt cache on the error path.

use std::ops::ControlFlow;

use anyhow::Result;

use super::{Engine, GenSlot, GreedyTrace};
use crate::openai::stream_text::StreamText;
use crate::sample::SampleParams;
use crate::tokenize::Tokenizer;

/// What a generation reports as it goes, to [`Engine::generate_events`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenEvent {
    /// The prompt is processed: its length in tokens. Sent once, before any token.
    Prompt(usize),
    /// A token appended to the output.
    Token(u32),
}

/// What a generation reports as it goes, to [`Engine::generate_text_events`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEvent<'a> {
    /// The prompt is processed: its length in tokens. Sent once, before any text.
    Prompt(usize),
    /// A piece of the completion no later token can change.
    Text(&'a str),
}

/// What the decode loop reports internally: the processed prompt, then each token
/// appended to the output (with the tokenizer that decodes it). `Break` ends the
/// generation there (a client that hung up).
enum Progress<'t> {
    Prompt(usize),
    Token(&'t Tokenizer, u32),
}

type Report<'a> = dyn FnMut(Progress<'_>) -> ControlFlow<()> + 'a;

impl Engine {
    /// Run generation: encode, decode loop with sampling.
    pub fn generate(&mut self, prompt: &str, params: SampleParams) -> Result<String> {
        self.generate_stream(prompt, params, |_| ControlFlow::Continue(()))
    }

    /// [`Self::generate`], calling `on_first` with the first generated token as soon as it
    /// is chosen — after the prompt is processed, before that token is forwarded. This is
    /// the time-to-first-token a streaming client sees. Not called when nothing is
    /// generated (the first token is EOS).
    pub fn generate_with_first(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on_first: impl FnOnce(u32),
    ) -> Result<String> {
        let mut on_first = Some(on_first);
        self.generate_stream(prompt, params, |t| {
            if let Some(f) = on_first.take() {
                f(t);
            }
            ControlFlow::Continue(())
        })
    }

    /// [`Self::generate`], calling `on_token` with every token appended to the output, in
    /// order, as soon as it is chosen (the first before it is forwarded, a speculative
    /// pass's accepted tokens when the pass ends). EOS is never reported. `Break` stops
    /// the generation: no further decode step runs, and what was generated is returned and
    /// cached as after any other finish.
    pub fn generate_stream(
        &mut self,
        prompt: &str,
        params: SampleParams,
        mut on_token: impl FnMut(u32) -> ControlFlow<()>,
    ) -> Result<String> {
        self.generate_events(prompt, params, |e| match e {
            TokenEvent::Prompt(_) => ControlFlow::Continue(()),
            TokenEvent::Token(t) => on_token(t),
        })
    }

    /// [`Self::generate_stream`], also told the prompt's token count once it is processed
    /// ([`TokenEvent::Prompt`], before any token). `Break` there stops the generation
    /// before its first decode step.
    pub fn generate_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        mut on: impl FnMut(TokenEvent) -> ControlFlow<()>,
    ) -> Result<String> {
        self.generate_reporting(prompt, &params, &mut |p| match p {
            Progress::Prompt(n) => on(TokenEvent::Prompt(n)),
            Progress::Token(_, t) => on(TokenEvent::Token(t)),
        })
    }

    /// [`Self::generate_stream`] as text: `on_text` receives each piece of the completion
    /// once no later token can change it, so the pieces concatenate to the returned text.
    /// `Break` stops the generation there, as in [`Self::generate_stream`].
    pub fn generate_text_stream(
        &mut self,
        prompt: &str,
        params: SampleParams,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<String> {
        self.generate_text_events(prompt, params, |e| match e {
            TextEvent::Prompt(_) => ControlFlow::Continue(()),
            TextEvent::Text(s) => on_text(s),
        })
    }

    /// [`Self::generate_text_stream`], also told the prompt's token count once it is
    /// processed ([`TextEvent::Prompt`], before any text). `Break` there stops the
    /// generation before its first decode step.
    pub fn generate_text_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on: impl FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String> {
        self.generate_text_events_marked(prompt, params, || {}, on)
    }

    /// [`Self::generate_text_events`], also calling `on_token` at every token appended to the
    /// output, before any text it completes: a clock marked there times the TOKENS (the one
    /// decode window `serve_metrics::GenerationClock` defines), even while text is held back
    /// for an incomplete UTF-8 sequence.
    pub fn generate_text_events_marked(
        &mut self,
        prompt: &str,
        params: SampleParams,
        mut on_token: impl FnMut(),
        mut on: impl FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String> {
        let mut text = StreamText::default();
        let (mut sent, mut stopped) = (0, false);
        let out = self.generate_reporting(prompt, &params, &mut |p| {
            let (tokenizer, t) = match p {
                Progress::Prompt(n) => {
                    stopped = on(TextEvent::Prompt(n)).is_break();
                    return if stopped { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
                }
                Progress::Token(tokenizer, t) => (tokenizer, t),
            };
            on_token();
            text.push(tokenizer, t);
            let stable = text.stable_len();
            if stable > sent {
                let flow = on(TextEvent::Text(&text.as_str()[sent..stable]));
                sent = stable;
                stopped = flow.is_break();
                return flow;
            }
            ControlFlow::Continue(())
        })?;
        if !stopped && text.as_str().len() > sent {
            let _ = on(TextEvent::Text(&text.as_str()[sent..]));
        }
        Ok(out)
    }

    /// Greedy decode plus last-step logits — M2 golden corpus vs llama.cpp.
    pub fn generate_greedy_trace(&mut self, prompt: &str, max_tokens: u32) -> Result<GreedyTrace> {
        let params = SampleParams {
            max_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            ..SampleParams::default()
        };
        let mut last_logits = Vec::new();
        let token_ids = self.run(prompt, &params, Some(&mut last_logits), &mut |_| ControlFlow::Continue(()))?;
        let text = self.tokenizer.decode(&token_ids)?;
        Ok(GreedyTrace { token_ids, text, last_logits })
    }

    fn generate_reporting(&mut self, prompt: &str, params: &SampleParams, on_token: &mut Report<'_>) -> Result<String> {
        let generated = self.run(prompt, params, None, on_token)?;
        self.tokenizer.decode(&generated)
    }

    /// The one prompt → decode → finish path: prefill, report the prompt, decode while the
    /// reports say `Continue`, cache, count. `last_logits` receives the logits after the
    /// last step. Returns the generated ids.
    fn run(
        &mut self,
        prompt: &str,
        params: &SampleParams,
        last_logits: Option<&mut Vec<f32>>,
        on_token: &mut Report<'_>,
    ) -> Result<Vec<u32>> {
        self.measured(|engine| engine.run_once(prompt, params, last_logits, on_token))
    }

    fn run_once(
        &mut self,
        prompt: &str,
        params: &SampleParams,
        last_logits: Option<&mut Vec<f32>>,
        on_token: &mut Report<'_>,
    ) -> Result<Vec<u32>> {
        let mut slot = self.prefill(prompt, params, false)?;
        self.last_prompt = slot.prompt_len;
        if on_token(Progress::Prompt(slot.prompt_len)).is_break() {
            slot.done = true;
        }
        let decoded = self.decode_reporting(&mut slot, params, on_token);
        if let Some(out) = last_logits {
            *out = slot.logits.values.clone();
        }
        let unforwarded = Self::unforwarded(&slot);
        self.last_finish = slot.finish;
        let generated = self.finish_after(slot, decoded)?;
        self.last_generated = generated.len();
        self.last_unforwarded = unforwarded;
        Ok(generated)
    }

    /// Decode `slot` to the end, reporting each appended token, or until a report says
    /// `Break`: the slot then ends where it is and finishes like any other.
    fn decode_reporting(&mut self, slot: &mut GenSlot, params: &SampleParams, on_token: &mut Report<'_>) -> Result<()> {
        let mut reported = 0;
        if !slot.done {
            let first = self.pick(slot, params)?;
            slot.pending = Some(first);
            if !self.tokenizer.is_end(first) {
                reported = 1;
                if on_token(Progress::Token(&self.tokenizer, first)).is_break() {
                    slot.done = true;
                }
            }
        }
        while !slot.done {
            self.leave_room(slot.state.n + 1, 1);
            self.step(slot, params)?;
            let generated = &slot.all_ids[slot.prompt_len..];
            for &t in &generated[reported.min(generated.len())..] {
                if on_token(Progress::Token(&self.tokenizer, t)).is_break() {
                    slot.done = true;
                    break;
                }
            }
            reported = reported.max(generated.len());
        }
        Ok(())
    }

    /// [`Self::finish`] after a decode that succeeded. After one that failed, the prompt
    /// state is still cached (the rows it holds are intact: decode only writes past the
    /// prompt), so a retry of the same prompt does not pay its prefill again.
    pub(super) fn finish_after(&mut self, slot: GenSlot, decoded: Result<()>) -> Result<Vec<u32>> {
        match decoded {
            Ok(()) => Ok(self.finish(slot)),
            Err(e) => {
                self.cache_prompt(slot);
                Err(e)
            }
        }
    }

    fn cache_prompt(&mut self, slot: GenSlot) {
        let GenSlot { mut all_ids, prompt_len, mut state, prompt_logits, .. } = slot;
        if let Some(logits) = prompt_logits {
            if state.rewind(prompt_len) {
                all_ids.truncate(prompt_len);
                self.prefix_cache.insert_owned(all_ids, state, logits);
            }
        }
        self.report_refusal("");
    }
}
