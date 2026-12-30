//! Where the experts of a loaded model are, as a log, `/api/ps` and `bfi bench` say it. The
//! choice between memory and disk is `choice`'s, by what `setting` reads.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod choice;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod setting;

use std::sync::Arc;

use bfi_models::ExpertStats;
use serde_json::{json, Value};

use crate::fit::format_bytes;

/// The code hosts read in front of the reason a model was not loaded for its memory.
pub const CPU_MEMORY_EXCEEDED: &str = "cpu_memory_exceeded";

/// The experts of a model that has some.
#[derive(Debug, Clone)]
pub enum Experts {
    /// All of them are in memory.
    Resident {
        /// Bytes of all of them in the file.
        file_bytes: u64,
        /// Bytes of those one token uses.
        token_bytes: u64,
    },
    /// They are read from the file when a token needs them.
    Paged {
        /// Bytes of all of them in the file.
        file_bytes: u64,
        /// Bytes all of them would take in memory.
        memory_bytes: u64,
        stats: Arc<ExpertStats>,
    },
}

/// The conversation that shares the memory with paged experts: what it takes beyond its plan
/// comes out of theirs.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct Conversation {
    pub(crate) stats: Arc<ExpertStats>,
    pub(crate) growth: Growth,
    /// Every [`Self::takes`], for a test of who calls it with what.
    #[cfg(test)]
    pub(crate) asked: std::sync::Mutex<Vec<(usize, usize)>>,
}

/// What a conversation takes, as the plan that chose the experts' budget counted it.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Growth {
    /// All that the plan counted.
    pub(crate) planned_bytes: u64,
    /// The K/V of a token, for as long as it is kept.
    pub(crate) kept_bytes: u64,
    /// What a pass holds for each of its own tokens, until it ends.
    pub(crate) pass_bytes: u64,
}

impl Growth {
    /// What a pass of `pass` tokens takes beyond the plan, when `kept` tokens, its own among
    /// them, and `cached` bytes of earlier conversations are in memory.
    fn over(&self, kept: usize, pass: usize, cached: usize) -> u64 {
        let [kept, pass] = [(kept, self.kept_bytes), (pass, self.pass_bytes)].map(|(tokens, each)| (tokens as u64).saturating_mul(each));
        kept.saturating_add(pass).saturating_add(cached as u64).saturating_sub(self.planned_bytes)
    }
}

impl Conversation {
    /// Before a pass: see [`Growth::over`].
    pub(crate) fn takes(&self, kept: usize, pass: usize, cached: usize) {
        #[cfg(test)]
        self.asked.lock().unwrap().push((kept, pass));
        self.stats.give_up(self.growth.over(kept, pass, cached));
    }
}

impl Experts {
    /// What the weights take in memory now, of a model whose weights take `all` bytes there with
    /// every expert.
    pub(crate) fn weights_held(&self, all: u64) -> u64 {
        match self {
            Self::Resident { .. } => all,
            Self::Paged { memory_bytes, stats, .. } => all.saturating_sub(*memory_bytes).saturating_add(stats.now().held_bytes),
        }
    }

    /// One line for the log of a load.
    pub fn line(&self) -> String {
        match self {
            Self::Resident { file_bytes, .. } => format!("experts resident: all {} of them in memory", format_bytes(*file_bytes)),
            Self::Paged { file_bytes, stats, .. } => {
                let now = stats.now();
                format!(
                    "experts paged: {} of them stay on disk, read through {} of memory; one token uses {}",
                    format_bytes(*file_bytes),
                    format_bytes(now.budget_bytes),
                    format_bytes(now.token_bytes)
                )
            }
        }
    }

    /// The `experts` object of an `/api/ps` row. `hitRate` is null before the first expert is
    /// asked for.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Resident { file_bytes, token_bytes } => {
                json!({ "memory": "resident", "fileBytes": file_bytes, "bytesPerToken": token_bytes })
            }
            Self::Paged { file_bytes, stats, .. } => {
                let now = stats.now();
                json!({
                    "memory": "paged",
                    "fileBytes": file_bytes,
                    "bytesPerToken": now.token_bytes,
                    "budgetBytes": now.budget_bytes,
                    "heldBytes": now.held_bytes,
                    "hitRate": now.hit_rate(),
                    "bytesRead": now.bytes_read,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_places_are_said_with_their_sizes() {
        let resident = Experts::Resident { file_bytes: 3 << 30, token_bytes: 1 << 20 };
        assert_eq!(resident.line(), "experts resident: all 3.00 GiB of them in memory");
        assert_eq!(resident.to_json(), json!({ "memory": "resident", "fileBytes": 3u64 << 30, "bytesPerToken": 1 << 20 }));
        assert_eq!(resident.weights_held(4 << 30), 4 << 30);

        let paged = Experts::Paged { file_bytes: 3 << 30, memory_bytes: 3 << 30, stats: Arc::new(ExpertStats::new(2 << 30, 1 << 20)) };
        assert_eq!(paged.line(), "experts paged: 3.00 GiB of them stay on disk, read through 2.00 GiB of memory; one token uses 1.00 MiB");
        let json = paged.to_json();
        assert_eq!((&json["memory"], &json["budgetBytes"], &json["bytesPerToken"]), (&json!("paged"), &json!(2u64 << 30), &json!(1 << 20)));
        assert_eq!((json.get("hitRate"), &json["bytesRead"], &json["heldBytes"]), (Some(&Value::Null), &json!(0), &json!(0)));
        assert_eq!(paged.weights_held(4 << 30), 1 << 30, "what is on disk is not in memory");
        let converted = Experts::Paged { file_bytes: 2 << 30, memory_bytes: 3 << 30, stats: Arc::default() };
        assert_eq!(converted.weights_held(4 << 30), 1 << 30, "counted as memory has it, not the file");
    }

    #[test]
    fn a_conversation_longer_than_its_plan_takes_from_the_experts() {
        let growth = Growth { planned_bytes: 1000, kept_bytes: 4, pass_bytes: 6 };
        for (kept, pass, cached, over) in [(100, 100, 0, 0), (100, 100, 1, 1), (150, 150, 20, 520), (0, 0, 0, 0)] {
            assert_eq!(growth.over(kept, pass, cached), over, "{kept} tokens, {pass} of this pass, {cached} bytes cached");
        }
        assert_eq!((growth.over(248, 1, 0), growth.over(249, 1, 0)), (0, 2), "a token of an earlier pass takes its K/V only");
    }
}
