//! The mixture-of-experts FFN every MoE family runs (`docs/design/moe.md`): the header's
//! routing data ([`spec`]), which experts a token gets ([`route`]), the layer itself
//! ([`forward`]) and where expert weights live ([`store`]). A family differs from another only
//! by its [`MoeRules`].
//!
//! The reference is llama.cpp's `build_moe_ffn` (`src/llama-graph.cpp`).

mod forward;
mod route;
mod spec;
mod store;

pub(crate) use forward::MoeFfn;
pub(crate) use spec::{Gating, MoeRules, MoeSpec};
pub(crate) use store::{ExpertStore, ResidentExperts};

#[cfg(test)]
pub(crate) use store::Expert;
