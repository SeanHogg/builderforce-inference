//! A forward-only decode window, for `bfi bench`'s llama-bench-method tg row: the same
//! `Model::forward` the generate loop calls per token, with none of the loop around it.

use std::time::Instant;

use anyhow::{ensure, Result};

use super::Engine;

/// What [`Engine::time_forward_only`] ran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForwardOnlyRun {
    /// One-token forwards run (and timed).
    pub forwards: usize,
    /// Wall seconds across all of them.
    pub secs: f64,
    /// The token fed to every forward.
    pub token: u32,
}

impl Engine {
    /// `n` forwards of one token each, from an empty KV cache: no prefill, no prefix cache,
    /// no sampling and no detokenizing, only `Model::forward` per position. The token is the
    /// tokenizer's BOS (id 0 when it has none), fed every time at the next position.
    pub fn time_forward_only(&self, n: usize) -> Result<ForwardOnlyRun> {
        ensure!(n <= self.model.n_ctx(), "{n} forwards do not fit the {}-token context", self.model.n_ctx());
        let token = self.tokenizer.bos().unwrap_or(0);
        self.leave_room(n, 1);
        // All of the room at once, so that no step is timed with a copy of the ones before it.
        let mut state = self.model.new_state(n)?;
        let t0 = Instant::now();
        for _ in 0..n {
            let pos = [state.n as i32];
            self.model.forward(&[token], &pos, &mut state)?;
        }
        Ok(ForwardOnlyRun { forwards: n, secs: t0.elapsed().as_secs_f64(), token })
    }
}
