//! What a `bfi bench` run read of a model's experts from disk, and the most memory the process
//! took.

use anyhow::Result;
use bfi_runtime::serve_metrics::{timed_generate, TimedGeneration};
use bfi_runtime::{Engine, ExpertUse, Experts, SampleParams};
use serde_json::{json, Value};

use crate::store::format_bytes;

/// The experts one run read, of a model whose experts are paged.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertRun {
    used: ExpertUse,
    /// Tokens the run forwarded, prompt and generated.
    tokens: usize,
}

/// [`timed_generate`] from an empty prefix cache, and what it read of paged experts.
pub(super) fn cold_run(engine: &mut Engine, prompt: &str, params: SampleParams) -> Result<(TimedGeneration, Option<ExpertRun>)> {
    engine.clear_prefix_cache();
    let before = paged_use(engine);
    let run = timed_generate(engine, prompt, params)?;
    let tokens = run.timing.prompt_tokens + run.timing.window_forwards();
    let read = paged_use(engine).zip(before).map(|(after, before)| ExpertRun { used: after.since(&before), tokens });
    Ok((run, read))
}

fn paged_use(engine: &Engine) -> Option<ExpertUse> {
    match engine.experts()? {
        Experts::Paged { stats, .. } => Some(stats.now()),
        Experts::Resident { .. } => None,
    }
}

impl ExpertRun {
    fn bytes_read_per_token(&self) -> f64 {
        self.used.bytes_read as f64 / self.tokens.max(1) as f64
    }

    /// The line for the run called `test`, without a `|`, so never a table row.
    pub(super) fn line(&self, test: &str) -> String {
        let hits = self.used.hit_rate().map_or_else(|| "-".into(), |rate| format!("{:.1}%", rate * 100.0));
        format!(
            "{test} experts from disk: hit rate {hits}, {} read per token of the {} it uses; {} of a {} budget held at most",
            format_bytes(self.bytes_read_per_token() as u64),
            format_bytes(self.used.token_bytes),
            format_bytes(self.used.peak_bytes),
            format_bytes(self.used.budget_bytes)
        )
    }

    /// The keys `--metrics-json` adds.
    pub(super) fn metrics(&self) -> [(&'static str, Value); 5] {
        [
            ("expertHitRate", json!(self.used.hit_rate())),
            ("expertBytesReadPerToken", json!(self.bytes_read_per_token())),
            ("expertBytesPerToken", json!(self.used.token_bytes)),
            ("expertBudgetBytes", json!(self.used.budget_bytes)),
            ("expertPeakBytes", json!(self.used.peak_bytes)),
        ]
    }
}

/// The most memory this process had in RAM at once, pages of mapped files included; `None` where
/// the system is not asked.
#[cfg(target_os = "linux")]
pub(super) fn peak_memory_bytes() -> Option<u64> {
    peak_of_status(&std::fs::read_to_string("/proc/self/status").ok()?)
}

#[cfg(windows)]
pub(super) fn peak_memory_bytes() -> Option<u64> {
    use std::ffi::c_void;

    /// `PROCESS_MEMORY_COUNTERS`, all of which the system fills in.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        /// The working set, four pool quotas, and the page file's use and peak.
        rest: [usize; 7],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32) -> i32;
    }

    let size = std::mem::size_of::<Counters>() as u32;
    let mut counters = Counters { size, ..Counters::default() };
    // SAFETY: the call writes at most `size` bytes into `counters`, which has the layout of
    // PROCESS_MEMORY_COUNTERS and outlives it.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } != 0;
    filled.then_some(counters.peak_working_set as u64)
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(super) fn peak_memory_bytes() -> Option<u64> {
    None
}

/// `VmHWM` of a `/proc/<pid>/status`, which is in KiB.
#[cfg(any(target_os = "linux", test))]
fn peak_of_status(status: &str) -> Option<u64> {
    let value = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?;
    value.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?.checked_mul(1024)
}

pub(super) fn peak_memory_line() -> String {
    let peak = peak_memory_bytes().map_or_else(|| "not measured".into(), format_bytes);
    format!("peak memory of the process: {peak}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(asked: u64, hits: u64, bytes_read: u64, tokens: usize) -> ExpertRun {
        let used = ExpertUse { budget_bytes: 8 << 20, token_bytes: 2 << 20, asked, hits, bytes_read, held_bytes: 0, peak_bytes: 6 << 20 };
        ExpertRun { used, tokens }
    }

    #[test]
    fn a_run_is_reported_per_token_it_forwarded() {
        let read = run(8, 6, 4 << 20, 4);
        assert_eq!(
            read.line("tg4"),
            "tg4 experts from disk: hit rate 75.0%, 1.00 MiB read per token of the 2.00 MiB it uses; 6.00 MiB of a 8.00 MiB budget held at most"
        );
        let metrics: std::collections::BTreeMap<_, _> = read.metrics().into();
        assert_eq!((&metrics["expertHitRate"], &metrics["expertBytesReadPerToken"]), (&json!(0.75), &json!(1048576.0)));
        assert_eq!((&metrics["expertPeakBytes"], &metrics["expertBudgetBytes"]), (&json!(6 << 20), &json!(8 << 20)));
        let nothing = run(0, 0, 0, 0);
        assert_eq!(nothing.metrics()[0].1, Value::Null, "no rate of nothing");
        assert!(nothing.line("tg0").contains("hit rate -"));
    }

    #[test]
    fn the_peak_is_read_from_the_systems_own_figure() {
        assert_eq!(peak_of_status("Name:\tbfi\nVmHWM:\t    2048 kB\nVmRSS:\t 1024 kB\n"), Some(2048 * 1024));
        assert_eq!(peak_of_status("Name:\tbfi\n"), None);
        // This test itself takes more than a page.
        assert!(peak_memory_bytes().is_none_or(|bytes| bytes > 4096));
        assert_eq!(peak_memory_bytes().is_some(), cfg!(any(target_os = "linux", windows)));
    }
}
