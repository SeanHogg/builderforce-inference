//! What the server needs from a loaded engine: one port, implemented by
//! [`bfi_runtime::Engine`] (and, in tests, by a scripted engine that needs no model file).

use std::ops::ControlFlow;

use anyhow::Result;
use bfi_runtime::{DeviceReport, DeviceUsage, EmbedInput, Engine, Experts, SampleParams, TextEvent, TokenEvent};

use crate::streaming::Usage;

pub(crate) trait ServeEngine: Send {
    fn resident_bytes(&self) -> u64 { 0 }
    fn chat_template(&self) -> bfi_runtime::ChatTemplate<'_>;
    fn n_ctx(&self) -> usize;
    /// [`Engine::device_report`]: the device this engine runs on, and why.
    fn device_report(&self) -> &DeviceReport;
    /// [`Engine::experts`]: where they are, of a model that has some.
    fn experts(&self) -> Option<Experts>;
    /// [`Engine::last_device_usage`]: what the last generation measured on the device.
    fn last_device_usage(&self) -> DeviceUsage;
    /// [`Engine::outlived_its_gpu`]: the next request loads the model again.
    fn outlived_its_gpu(&self) -> bool;
    /// [`Engine::is_on_gpu`]: it goes before another model is loaded.
    fn is_on_gpu(&self) -> bool;
    /// [`Engine::held_bytes`]: what dropping it leaves for another model.
    fn held_bytes(&self) -> u64;
    /// [`Engine::generate_events`].
    fn generate_events(&mut self, prompt: &str, params: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String>;
    /// [`Engine::generate_text_events_marked`]: `on_token` at every token, `on` with the text.
    fn generate_text_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on_token: &mut dyn FnMut(),
        on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String>;
    /// [`Engine::embed_counted_cut`].
    fn embed_counted_cut(&self, text: &str) -> Result<(Vec<f32>, EmbedInput)>;
    /// The token counts of the last generation and how it ended (no timings:
    /// [`crate::Loaded::timed`] adds them).
    fn usage(&self) -> Usage;
    /// [`Engine::forwarded_tokens`]: prompt tokens run through the model so far, so a
    /// generation that forwards fewer than its prompt has was a prefix-cache hit.
    fn forwarded_tokens(&self) -> u64;
    /// [`Engine::last_unforwarded_tokens`]: generated tokens of the last generation that
    /// were never forwarded (a tool call's last token), so the decode rate counts the
    /// forwards actually run.
    fn unforwarded_tokens(&self) -> usize;
}

/// What a generation callback answers: `Break` once `stop` holds.
pub(crate) fn stop_if(stop: bool) -> ControlFlow<()> {
    if stop {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

impl ServeEngine for Engine {
    fn resident_bytes(&self) -> u64 {
        self.weight_bytes() + self.prefix_cache_bytes() as u64
    }

    fn chat_template(&self) -> bfi_runtime::ChatTemplate<'_> {
        self.tokenizer().model_chat_template()
    }

    fn n_ctx(&self) -> usize {
        Engine::n_ctx(self)
    }

    fn device_report(&self) -> &DeviceReport {
        Engine::device_report(self)
    }

    fn experts(&self) -> Option<Experts> {
        Engine::experts(self).cloned()
    }

    fn last_device_usage(&self) -> DeviceUsage {
        Engine::last_device_usage(self)
    }

    fn outlived_its_gpu(&self) -> bool {
        Engine::outlived_its_gpu(self)
    }

    fn is_on_gpu(&self) -> bool {
        Engine::is_on_gpu(self)
    }

    fn held_bytes(&self) -> u64 {
        Engine::held_bytes(self)
    }

    fn generate_events(&mut self, prompt: &str, params: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String> {
        Engine::generate_events(self, prompt, params, on)
    }

    fn generate_text_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on_token: &mut dyn FnMut(),
        on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String> {
        Engine::generate_text_events_marked(self, prompt, params, on_token, on)
    }

    fn embed_counted_cut(&self, text: &str) -> Result<(Vec<f32>, EmbedInput)> {
        Engine::embed_counted_cut(self, text)
    }

    fn usage(&self) -> Usage {
        Usage { finish: self.last_finish(), ..Usage::counts(self.last_prompt_tokens(), self.last_generated_tokens()) }
    }

    fn forwarded_tokens(&self) -> u64 {
        Engine::forwarded_tokens(self)
    }

    fn unforwarded_tokens(&self) -> usize {
        Engine::last_unforwarded_tokens(self)
    }
}

#[cfg(test)]
pub(crate) mod scripted {
    //! An engine that "generates" a fixed list of pieces, one per token, and records
    //! what it was asked to do.

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, OnceLock};

    use bfi_runtime::PromptError;

    use super::*;

    /// The device a [`Scripted`] engine reports: no backend's name, so a test sees where
    /// a reported device came from.
    pub(crate) const DEVICE: &str = "scripted-device";

    /// The report of a [`Scripted`] engine that was given none: [`DEVICE`] and nothing else.
    pub(crate) fn plain_report() -> DeviceReport {
        DeviceReport { device: DEVICE.into(), adapter: None, reason: None, features: Vec::new() }
    }

    #[derive(Default)]
    pub(crate) struct Scripted {
        pub pieces: Vec<String>,
        pub prompt_tokens: usize,
        /// The context window it reports.
        pub n_ctx: usize,
        /// Generations started (each would have prefilled its prompt).
        pub runs: Arc<AtomicUsize>,
        /// Pieces produced.
        pub made: Arc<AtomicUsize>,
        /// Texts embedded.
        pub embedded: Arc<AtomicUsize>,
        pub pause: Option<Pause>,
        /// The last generation's counts, as [`ServeEngine::usage`] reports them.
        pub last: Usage,
        /// Prompt tokens each generation takes from the prefix cache (not forwarded).
        pub cached_prompt_tokens: usize,
        /// Prompt tokens forwarded so far ([`ServeEngine::forwarded_tokens`]).
        pub forwarded: u64,
        /// The model's chat template, if any.
        pub template: &'static str,
        /// The refusal every prompt and embedded text gets, if any.
        pub refuse: Option<fn() -> PromptError>,
        /// The device it reports; [`plain_report`] when `None`.
        pub report: Option<DeviceReport>,
        /// Where its experts are, if it has some.
        pub experts: Option<Experts>,
        /// What every generation measures on that device.
        pub device_usage: DeviceUsage,
        /// The GPU a measurement chose for it is gone.
        pub gpu_lost: bool,
        /// Whether its model is on a GPU.
        pub on_gpu: bool,
        /// The memory it gives back.
        pub held_bytes: u64,
        /// Held as long as it lives, as its memory is.
        pub memory: Option<Arc<()>>,
    }

    /// Holds a generation, or an embedding request, at one point until the test lets it
    /// go: after `after` pieces (texts), or with `after` 0 before the prompt is reported.
    pub(crate) struct Pause {
        after: usize,
        paused: mpsc::Sender<()>,
        resume: mpsc::Receiver<()>,
    }

    impl Pause {
        /// The pause, what tells the test it has paused, and what lets it go on.
        pub(crate) fn after(after: usize) -> (Self, mpsc::Receiver<()>, mpsc::Sender<()>) {
            let (paused, paused_rx) = mpsc::channel();
            let (resume_tx, resume) = mpsc::channel();
            (Self { after, paused, resume }, paused_rx, resume_tx)
        }

        fn at(&self, done: usize) {
            if done == self.after {
                let _ = self.paused.send(());
                let _ = self.resume.recv();
            }
        }
    }

    impl Scripted {
        pub(crate) fn saying(pieces: &[&str], prompt_tokens: usize) -> Self {
            Self { pieces: pieces.iter().map(|s| s.to_string()).collect(), prompt_tokens, n_ctx: 4096, ..Self::default() }
        }

        fn accept(&self) -> Result<()> {
            self.refuse.map_or(Ok(()), |refusal| Err(refusal().into()))
        }

        fn pause_at(&self, done: usize) {
            if let Some(p) = &self.pause {
                p.at(done);
            }
        }

        /// The pieces, one per token, until `on` says `Break`.
        fn run(&mut self, mut on: impl FnMut(usize, &str) -> ControlFlow<()>, mut on_prompt: impl FnMut(usize) -> ControlFlow<()>) -> String {
            self.runs.fetch_add(1, Ordering::SeqCst);
            self.pause_at(0);
            let mut out = String::new();
            let mut n = 0;
            self.forwarded += self.prompt_tokens.saturating_sub(self.cached_prompt_tokens) as u64;
            if on_prompt(self.prompt_tokens).is_continue() {
                for (i, piece) in self.pieces.iter().enumerate() {
                    self.made.fetch_add(1, Ordering::SeqCst);
                    out.push_str(piece);
                    n += 1;
                    if on(i, piece).is_break() {
                        break;
                    }
                    self.pause_at(n);
                }
            }
            self.last = Usage::counts(self.prompt_tokens, n);
            out
        }
    }

    impl ServeEngine for Scripted {
        fn chat_template(&self) -> bfi_runtime::ChatTemplate<'_> {
            self.template.into()
        }

        fn n_ctx(&self) -> usize {
            self.n_ctx
        }

        fn device_report(&self) -> &DeviceReport {
            static PLAIN: OnceLock<DeviceReport> = OnceLock::new();
            self.report.as_ref().unwrap_or_else(|| PLAIN.get_or_init(plain_report))
        }

        fn experts(&self) -> Option<Experts> {
            self.experts.clone()
        }

        fn last_device_usage(&self) -> DeviceUsage {
            self.device_usage
        }

        fn outlived_its_gpu(&self) -> bool {
            self.gpu_lost
        }

        fn is_on_gpu(&self) -> bool {
            self.on_gpu
        }

        fn held_bytes(&self) -> u64 {
            self.held_bytes
        }

        fn generate_events(&mut self, _: &str, _: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String> {
            self.accept()?;
            let on = std::cell::RefCell::new(on);
            Ok(self.run(|i, _| (on.borrow_mut())(TokenEvent::Token(i as u32)), |n| (on.borrow_mut())(TokenEvent::Prompt(n))))
        }

        fn generate_text_events(
            &mut self,
            _: &str,
            _: SampleParams,
            on_token: &mut dyn FnMut(),
            on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
        ) -> Result<String> {
            self.accept()?;
            let on = std::cell::RefCell::new(on);
            Ok(self.run(
                |_, piece| {
                    on_token();
                    (on.borrow_mut())(TextEvent::Text(piece))
                },
                |n| (on.borrow_mut())(TextEvent::Prompt(n)),
            ))
        }

        /// One token per word.
        fn embed_counted_cut(&self, text: &str) -> Result<(Vec<f32>, EmbedInput)> {
            self.accept()?;
            let done = self.embedded.fetch_add(1, Ordering::SeqCst) + 1;
            self.pause_at(done);
            Ok((vec![0.6, 0.8], EmbedInput { ids: vec![0; text.split_whitespace().count()], cut: 0 }))
        }

        fn usage(&self) -> Usage {
            self.last
        }

        fn forwarded_tokens(&self) -> u64 {
            self.forwarded
        }

        /// Every scripted piece is "forwarded".
        fn unforwarded_tokens(&self) -> usize {
            0
        }
    }
}
