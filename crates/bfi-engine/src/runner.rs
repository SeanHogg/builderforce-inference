//! The loaded model on its backend, behind the handful of operations `chat` drives —
//! so the chat loop (prompt-prefix reuse, abortable prefill, decode) is written once.
//!
//! - GPU: `Qwen3Resident` enqueues kernels; the logits readback is the one host sync per
//!   step (in a browser it also yields to the event loop).
//! - CPU: `Session` computes synchronously on the calling thread; each step is followed
//!   by [`Host::yield_now`] so an abort or a repaint gets in where the host has an event
//!   loop on this thread.

#[cfg(feature = "webgpu")]
use bfi_models::Qwen3Resident;
use bfi_models::{Logits, Rewind, SeqState, Session, Snapshot, StateCaps, StopCheck};
use bfi_prefix::PrefixCache;

#[cfg(feature = "webgpu")]
use crate::errors::error;
use crate::cpu_passes::CpuPasses;
use crate::errors::{classify, EngineError, Kind};
use crate::host::Host;

/// Default CPU yield interval, also kept on wasm and for a draft model.
pub const CPU_PREFILL_YIELD_TOKENS: usize = 4;
pub(crate) const SMALL_QWEN_MAX: u64 = 1_000_000_000;

pub enum Runner {
    #[cfg(feature = "webgpu")]
    Gpu(Box<Qwen3Resident>),
    Cpu(Session, CpuPasses),
}

impl Runner {
    pub fn backend(&self) -> &'static str {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => "webgpu",
            Self::Cpu(..) => "cpu",
        }
    }
    pub fn architecture(&self) -> &'static str {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.architecture(),
            Self::Cpu(s, _) => s.architecture(),
        }
    }
    pub fn n_ctx(&self) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.n_ctx(),
            Self::Cpu(s, _) => s.n_ctx(),
        }
    }
    pub fn n_vocab(&self) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.n_vocab(),
            Self::Cpu(s, _) => s.n_vocab(),
        }
    }
    pub fn params(&self) -> u64 {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.params(),
            Self::Cpu(s, _) => s.params(),
        }
    }
    /// GPU KV cache in f16 (a GPU with `shader-f16`); false on the CPU, whose cache type
    /// is `LoadOptions::cpu_kv_dtype`.
    pub fn kv_f16(&self) -> bool {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.kv_f16(),
            Self::Cpu(..) => false,
        }
    }
    pub fn n_past(&self) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.n_past(),
            Self::Cpu(s, _) => s.n_past(),
        }
    }
    /// Empty the sequence (a recurrent model restarts from a fresh state).
    pub fn reset(&mut self) {
        self.rewind(0);
    }

    /// Keep only the first `n` tokens (the backend's own rewind: KV rows past `n` are
    /// overwritten). A recurrent model cannot rewind mid-sequence and restarts empty, so
    /// speculative decoding (which rolls back) never runs on one — see [`Self::is_recurrent`].
    pub fn rewind(&mut self, n: usize) {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.rewind(n),
            Self::Cpu(s, _) => s.rewind(n),
        }
    }

    /// What the live sequence can do.
    fn state_caps(&self) -> StateCaps {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.state_caps(),
            Self::Cpu(s, _) => s.state().caps(),
        }
    }

    /// Whether the sequence carries recurrent state (qwen35): it cannot roll back a
    /// rejected speculative suffix.
    pub fn is_recurrent(&self) -> bool {
        self.state_caps().rewind == Rewind::No
    }

    /// Resume from a prefix-cache state: the sequence becomes exactly `state` (`state.n`
    /// tokens).
    pub async fn restore(&mut self, state: SeqState) -> Result<(), EngineError> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.restore_rows(&state, state.n).await.map_err(|e| classify(Kind::Engine, &e)),
            Self::Cpu(s, _) => {
                s.set_state(state);
                Ok(())
            }
        }
    }

    /// Whether caching the sequence is a host memcpy (CPU), not a GPU readback.
    pub fn cheap_snapshot(&self) -> bool {
        self.state_caps().snapshot == Snapshot::Host
    }

    /// Host bytes caching the current `n`-token sequence would copy; `0` where it is a
    /// cheap host memcpy (the CPU backend). Lets `chat` skip a GPU readback the cache
    /// would discard.
    pub fn snapshot_bytes(&self, n: usize) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.kv_snapshot_bytes(n),
            Self::Cpu(..) => {
                let _ = n;
                0
            }
        }
    }

    /// Cache the current sequence — `tokens` (exactly what the backend holds) and the
    /// `logits` of their last token — in `cache`. The GPU reads its KV rows back (one
    /// host sync); the CPU copies its used rows.
    pub async fn snapshot(
        &self,
        cache: &mut PrefixCache,
        tokens: &[u32],
        logits: &[f32],
    ) -> Result<(), EngineError> {
        let logits = Logits { values: logits.to_vec() };
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => {
                let state = m.export_kv().await.map_err(|e| classify(Kind::Engine, &e))?;
                cache.insert_owned(tokens.to_vec(), state, logits);
            }
            Self::Cpu(s, _) => cache.insert_copy(tokens, s.state(), &logits),
        }
        Ok(())
    }

    /// After a step that failed, once what it made is dropped: nothing of it is left for the
    /// next one ([`Qwen3Resident::discard_failed_work`]). The CPU keeps nothing.
    pub fn discard_failed_work(&self) {
        #[cfg(feature = "webgpu")]
        if let Self::Gpu(m) = self {
            m.discard_failed_work();
        }
    }

    /// Prompt tokens fed between host yields during prefill.
    pub fn prefill_group(&self) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => m.prefill_yield_tokens(),
            Self::Cpu(_, passes) => passes.group(),
        }
        .max(1)
    }

    /// Only the measured native Qwen3 tier opts in, on a fresh prompt.
    pub(crate) fn fresh_prompt_boundary(&self) -> Option<usize> {
        match self {
            Self::Cpu(s, passes) if passes.is_measured_tier() && s.n_past() == 0
                && s.params() <= SMALL_QWEN_MAX => Some(bfi_models::kv_rows(0, s.n_ctx())),
            _ => None,
        }
    }

    /// Let `check` end a pass on the CPU that runs experts.
    pub(crate) fn stop_passes_when(&self, check: Option<StopCheck>) {
        match self {
            Self::Cpu(s, _) => s.stop_when(check),
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => drop(check),
        }
    }

    /// A draft model that takes `bytes` stays beside this one.
    pub(crate) fn leave_to_draft(&mut self, bytes: u64) {
        match self {
            Self::Cpu(_, passes) => passes.leave_to_draft(bytes),
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => (),
        }
    }

    pub(crate) fn reserve_prompt_tail(&mut self, prompt_len: usize) -> Result<(), EngineError> {
        match self {
            Self::Cpu(s, _) => s.reserve_prompt_tail(prompt_len).map_err(|e| classify(Kind::Engine, &e)),
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => Ok(()),
        }
    }

    /// Append `tokens` without logits (a leading prompt group), then yield.
    pub async fn prefill(&mut self, tokens: &[u32], host: &impl Host) -> Result<(), EngineError> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => {
                let _ = host;
                m.prefill_group(tokens).await.map_err(|e| classify(Kind::Engine, &e))
            }
            Self::Cpu(s, passes) => {
                passes.run(tokens.len(), || s.prefill(tokens)).map_err(|e| classify(Kind::Engine, &e))?;
                host.yield_now().await;
                Ok(())
            }
        }
    }

    /// Append `tokens` and return the logits after EVERY one of them (row `i` follows
    /// `tokens[..=i]`) — a speculative verify. The CPU scores them in one `forward_each`
    /// pass (batched for qwen3 / qwen35); the GPU runs one forward + readback per token
    /// (its kernels return the last row only), so a GPU verify is correct but not faster.
    pub async fn logits_each(&mut self, tokens: &[u32], host: &impl Host) -> Result<Vec<Vec<f32>>, EngineError> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => {
                let mut rows = Vec::with_capacity(tokens.len());
                for &t in tokens {
                    rows.push(self.logits(&[t], host).await?);
                }
                Ok(rows)
            }
            Self::Cpu(s, passes) => {
                let rows = passes.run(tokens.len(), || s.forward_each(tokens)).map_err(|e| classify(Kind::Engine, &e))?;
                host.yield_now().await;
                Ok(rows)
            }
        }
    }

    /// One embedding for `tokens` on an empty sequence (the recipe in `bfi_models::embed`),
    /// whatever was cached being dropped. CPU only: the GPU-resident model reads back
    /// logits, not hidden states, so a GPU engine refuses — create the engine with
    /// `backend: 'cpu'` to embed.
    pub async fn embed(&mut self, tokens: &[u32], host: &impl Host) -> Result<Vec<f32>, EngineError> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(_) => {
                let _ = (tokens, host);
                Err(error(Kind::Engine, "embeddings need the CPU backend: create the engine with backend 'cpu'"))
            }
            Self::Cpu(s, passes) => {
                let longest = tokens.len().min(Session::EMBED_PASS_TOKENS);
                let vector = passes.run(longest, || s.embed(tokens)).map_err(|e| classify(Kind::Engine, &e))?;
                host.yield_now().await;
                Ok(vector)
            }
        }
    }

    /// Append `tokens` and return the last token's logits on the host.
    pub async fn logits(&mut self, tokens: &[u32], host: &impl Host) -> Result<Vec<f32>, EngineError> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Gpu(m) => {
                let _ = host;
                m.logits(tokens).await.map_err(|e| classify(Kind::Engine, &e))
            }
            Self::Cpu(s, passes) => {
                let logits = passes.run(tokens.len(), || s.forward(tokens)).map_err(|e| classify(Kind::Engine, &e))?;
                host.yield_now().await;
                Ok(logits)
            }
        }
    }
}
