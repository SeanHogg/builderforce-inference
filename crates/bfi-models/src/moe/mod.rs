//! The mixture-of-experts FFN every MoE family runs (`docs/design/moe.md`): the header's
//! routing data ([`spec`]), which experts a token gets ([`route`]), the layer itself
//! ([`forward`]) and where expert weights live ([`store`], [`arriving`] while a stream brings
//! them, and `paged` for a model larger than memory). [`stop`] ends a pass between two experts. A
//! family differs from another only by its [`MoeRules`].
//!
//! The reference is llama.cpp's `build_moe_ffn` (`src/llama-graph.cpp`).

mod arriving;
mod forward;
// Reads files, from threads: a browser has neither.
#[cfg(not(target_arch = "wasm32"))]
mod paged;
mod paged_sizes;
mod paged_stats;
mod paged_times;
mod route;
mod spec;
mod stop;
mod store;

pub(crate) use arriving::ArrivingExperts;
pub(crate) use forward::MoeFfn;
#[cfg(not(target_arch = "wasm32"))]
pub use paged::ExpertBudget;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use paged::{PagedExperts, Room};
pub use paged_sizes::ExpertSizes;
pub use paged_stats::{ExpertStats, ExpertUse};
pub use paged_times::ExpertTimes;
pub(crate) use stop::StoppableExperts;
pub use stop::{PassStopped, StopCheck};
pub(crate) use spec::{Gating, MoeRules, MoeSpec, SelectionBias};
pub(crate) use store::{ExpertStore, ResidentExperts};

#[cfg(test)]
pub(crate) use store::Expert;
