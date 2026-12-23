//! What the server needs from a loaded engine: one port, implemented by
//! [`bfi_runtime::Engine`] (and, in tests, by a scripted engine that needs no model file).

use std::ops::ControlFlow;

use anyhow::Result;
use bfi_runtime::{Engine, SampleParams, TextEvent, TokenEvent};

use crate::streaming::Usage;

pub(crate) trait ServeEngine: Send {
    fn chat_template(&self) -> Option<&str>;
    fn n_ctx(&self) -> usize;
    /// [`Engine::generate_events`].
    fn generate_events(&mut self, prompt: &str, params: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String>;
    /// [`Engine::generate_text_events`].
    fn generate_text_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String>;
    /// [`Engine::embed_counted`].
    fn embed_counted(&self, text: &str) -> Result<(Vec<f32>, usize)>;
    /// The token counts of the last generation.
    fn usage(&self) -> Usage;
}

impl ServeEngine for Engine {
    fn chat_template(&self) -> Option<&str> {
        Engine::chat_template(self)
    }

    fn n_ctx(&self) -> usize {
        Engine::n_ctx(self)
    }

    fn generate_events(&mut self, prompt: &str, params: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String> {
        Engine::generate_events(self, prompt, params, on)
    }

    fn generate_text_events(
        &mut self,
        prompt: &str,
        params: SampleParams,
        on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
    ) -> Result<String> {
        Engine::generate_text_events(self, prompt, params, on)
    }

    fn embed_counted(&self, text: &str) -> Result<(Vec<f32>, usize)> {
        Engine::embed_counted(self, text)
    }

    fn usage(&self) -> Usage {
        Usage { prompt_tokens: self.last_prompt_tokens(), completion_tokens: self.last_generated_tokens() }
    }
}

#[cfg(test)]
pub(crate) mod scripted {
    //! An engine that "generates" a fixed list of pieces, one per token, and records
    //! what it was asked to do.

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Duration;

    use super::*;

    #[derive(Default)]
    pub(crate) struct Scripted {
        pub pieces: Vec<String>,
        pub prompt_tokens: usize,
        /// Sleep before each piece.
        pub pace: Duration,
        /// Generations started (each would have prefilled its prompt).
        pub runs: Arc<AtomicUsize>,
        /// Pieces produced.
        pub made: Arc<AtomicUsize>,
        /// Told when a generation starts.
        pub entered: Option<Mutex<mpsc::Sender<()>>>,
        /// The last generation's counts, as [`ServeEngine::usage`] reports them.
        pub last: Usage,
    }

    impl Scripted {
        pub(crate) fn saying(pieces: &[&str], prompt_tokens: usize) -> Self {
            Self { pieces: pieces.iter().map(|s| s.to_string()).collect(), prompt_tokens, ..Self::default() }
        }

        /// The pieces, one per token, until `on` says `Break`.
        fn run(&mut self, mut on: impl FnMut(usize, &str) -> ControlFlow<()>, mut on_prompt: impl FnMut(usize) -> ControlFlow<()>) -> String {
            self.runs.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = &self.entered {
                let _ = tx.lock().unwrap().send(());
            }
            let mut out = String::new();
            let mut n = 0;
            if on_prompt(self.prompt_tokens).is_continue() {
                for (i, piece) in self.pieces.iter().enumerate() {
                    std::thread::sleep(self.pace);
                    self.made.fetch_add(1, Ordering::SeqCst);
                    out.push_str(piece);
                    n += 1;
                    if on(i, piece).is_break() {
                        break;
                    }
                }
            }
            self.last = Usage { prompt_tokens: self.prompt_tokens, completion_tokens: n };
            out
        }
    }

    /// Load `engine` into `state` as the model `name`.
    pub(crate) fn install(state: &crate::AppState, name: &str, engine: Scripted) {
        let mut slot = state.inner.engine.lock();
        state.inner.install(&mut slot, crate::Loaded { name: name.into(), engine: Box::new(engine) });
    }

    /// POST `body` to `uri` on a router over `state`: the status and the body text.
    pub(crate) async fn post(state: &crate::AppState, uri: &str, body: &str) -> (axum::http::StatusCode, String) {
        text(request(crate::router(state.clone()), "POST", uri, body, None).await).await
    }

    /// GET `uri` on a router over `state`: the status and the body text.
    pub(crate) async fn get(state: &crate::AppState, uri: &str) -> (axum::http::StatusCode, String) {
        text(request(crate::router(state.clone()), "GET", uri, "", None).await).await
    }

    /// One request to `app`: a JSON body when `body` is not empty, a bearer token when
    /// `auth` is given.
    pub(crate) async fn request(
        app: axum::Router,
        method: &str,
        uri: &str,
        body: &str,
        auth: Option<&str>,
    ) -> axum::http::Response<axum::body::Body> {
        use tower::ServiceExt;
        let mut b = axum::http::Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            b = b.header("content-type", "application/json");
        }
        if let Some(t) = auth {
            b = b.header("authorization", format!("Bearer {t}"));
        }
        app.oneshot(b.body(axum::body::Body::from(body.to_string())).unwrap()).await.unwrap()
    }

    async fn text(res: axum::http::Response<axum::body::Body>) -> (axum::http::StatusCode, String) {
        use http_body_util::BodyExt;
        let status = res.status();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    /// A server whose loaded model "m" answers `pieces` to a 7-token prompt.
    pub(crate) fn serving(pieces: &[&str]) -> crate::AppState {
        let state = crate::AppState::new(crate::ServerConfig::default());
        install(&state, "m", Scripted::saying(pieces, 7));
        state
    }

    impl ServeEngine for Scripted {
        fn chat_template(&self) -> Option<&str> {
            None
        }

        fn n_ctx(&self) -> usize {
            4096
        }

        fn generate_events(&mut self, _: &str, _: SampleParams, on: &mut dyn FnMut(TokenEvent) -> ControlFlow<()>) -> Result<String> {
            let on = std::cell::RefCell::new(on);
            Ok(self.run(|i, _| (on.borrow_mut())(TokenEvent::Token(i as u32)), |n| (on.borrow_mut())(TokenEvent::Prompt(n))))
        }

        fn generate_text_events(
            &mut self,
            _: &str,
            _: SampleParams,
            on: &mut dyn FnMut(TextEvent<'_>) -> ControlFlow<()>,
        ) -> Result<String> {
            let on = std::cell::RefCell::new(on);
            Ok(self.run(|_, piece| (on.borrow_mut())(TextEvent::Text(piece)), |n| (on.borrow_mut())(TextEvent::Prompt(n))))
        }

        fn embed_counted(&self, text: &str) -> Result<(Vec<f32>, usize)> {
            Ok((vec![0.6, 0.8], text.split_whitespace().count()))
        }

        fn usage(&self) -> Usage {
            self.last
        }
    }
}
