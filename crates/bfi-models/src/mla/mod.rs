//! DeepSeek's multi-head latent attention (`docs/design/moe.md`): one compressed row a position
//! that serves every head. The header's numbers ([`spec`]), a layer's weights ([`weights`]) and
//! what it computes ([`forward`]).
//!
//! The reference is llama.cpp b13628 (`src/models/deepseek2.cpp`).

mod forward;
mod spec;
mod weights;

pub(crate) use spec::{LatentRules, LatentSpec};
pub(crate) use weights::{holds_both, is_stack, widened_bytes, LatentAttn};
