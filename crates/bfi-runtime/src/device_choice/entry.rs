//! What the cache holds for one key: the speeds a probe measured, and beside them how the GPU
//! failed. `at` is in seconds since the Unix epoch.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::decision::ProbeRates;

/// A failure that can pass keeps the GPU off for a day (estimated).
const PASSES_AFTER_SECS: u64 = 24 * 60 * 60;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed: Option<Failed>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Measured {
    pub rates: ProbeRates,
    /// The highest share of the CPU in use by others during the probe, 0 to 1; `None` when
    /// not known.
    pub cpu_load: Option<f32>,
    pub at: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failed {
    pub reason: String,
    /// It ended processes, so only a new measurement asked for, or another key, tries again.
    /// Else it passes after a day.
    pub lasting: bool,
    pub at: u64,
}

impl Failed {
    /// Whether it still keeps the GPU off at `now`. One from the future says that the clock
    /// went back, so nobody knows its age, and it has passed.
    fn holds(&self, now: u64) -> bool {
        self.lasting || now.checked_sub(self.at).is_some_and(|age| age < PASSES_AFTER_SECS)
    }
}

impl Entry {
    /// The failure that keeps the GPU off now.
    pub fn failure(&self) -> Option<&Failed> {
        self.failed.as_ref().filter(|failed| failed.holds(unix_now()))
    }

    /// When it last changed.
    pub(super) fn at(&self) -> u64 {
        let measured = self.measured.as_ref().map_or(0, |m| m.at);
        measured.max(self.failed.as_ref().map_or(0, |f| f.at))
    }
}

pub(super) fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_a_failure_passes_after_a_day_unless_it_ended_processes() {
        let failed = |lasting| Failed { reason: "full".into(), lasting, at: 1_000_000 };
        for (now, holds) in [
            (1_000_000, true),
            (1_000_000 + PASSES_AFTER_SECS - 1, true),
            (1_000_000 + PASSES_AFTER_SECS, false),
            // The clock went back.
            (999_999, false),
        ] {
            assert_eq!(failed(false).holds(now), holds, "at {now}");
            assert!(failed(true).holds(now), "at {now}");
        }
    }
}
