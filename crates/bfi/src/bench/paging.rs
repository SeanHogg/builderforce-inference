//! What a `bfi bench` run read of a model's experts from disk, and the most memory the process
//! took.

use std::sync::Arc;

use anyhow::Result;
use bfi_runtime::serve_metrics::{timed_generate_marked, TimedGeneration};
use bfi_runtime::{Engine, ExpertStats, ExpertUse, Experts, SampleParams};
use serde_json::{json, Value};

use crate::store::format_bytes;

/// The experts one run read, of a model whose experts are paged.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertRun {
    used: ExpertUse,
    /// Tokens the run forwarded, prompt and generated.
    tokens: usize,
    /// `None` when nothing was forwarded after the prompt.
    decode: Option<Decode>,
}

/// The decode window of a run (`bfi_runtime::serve_metrics::GenerationTiming`).
#[derive(Clone, Copy, Debug)]
struct Decode {
    used: ExpertUse,
    forwards: usize,
    secs: f64,
}

/// `bfi_runtime::serve_metrics::timed_generate` from an empty prefix cache, and what it read of
/// paged experts.
pub(super) fn cold_run(engine: &mut Engine, prompt: &str, params: SampleParams) -> Result<(TimedGeneration, Option<ExpertRun>)> {
    engine.clear_prefix_cache();
    let stats = paged_stats(engine);
    let now = || stats.as_ref().map(|stats| stats.now());
    let (before, mut window) = (now(), None);
    let run = timed_generate_marked(engine, prompt, params, || {
        let Some(now) = now() else { return };
        window = Some((window.map_or(now, |(first, _)| first), now));
    })?;
    let (secs, forwards) = (run.timing.decode_secs, run.timing.window_forwards());
    let decode = window.filter(|_| forwards > 0).map(|(first, last)| Decode { used: last.since(&first), forwards, secs });
    let tokens = run.timing.prompt_tokens + forwards;
    let read = now().zip(before).map(|(after, before)| ExpertRun { used: after.since(&before), tokens, decode });
    Ok((run, read))
}

fn paged_stats(engine: &Engine) -> Option<Arc<ExpertStats>> {
    match engine.experts()? {
        Experts::Paged { stats, .. } => Some(Arc::clone(stats)),
        Experts::Resident { .. } => None,
    }
}

impl Decode {
    fn bytes_read_per_token(&self) -> f64 {
        self.used.bytes_read as f64 / self.forwards as f64
    }

    /// Milliseconds a token's experts were waited for. The run has one caller, so they are of the
    /// window's own time.
    fn waited_ms(&self) -> f64 {
        self.used.times.waited_ns as f64 / 1e6 / self.forwards as f64
    }

    /// The rest of a token's time: its products, the sampling.
    fn computed_ms(&self) -> f64 {
        (self.secs * 1e3 / self.forwards as f64 - self.waited_ms()).max(0.0)
    }

    /// Milliseconds of a total `ns` of the readers that each of their jobs took.
    fn ms_per_job(&self, ns: u64) -> Option<f64> {
        let jobs = self.used.times.jobs;
        (jobs > 0).then(|| ns as f64 / 1e6 / jobs as f64)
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

    /// The line under it: what a decoded token read and where its time went, and a job of a
    /// reader, one projection of one expert.
    pub(super) fn decode_line(&self, test: &str) -> Option<String> {
        let decode = self.decode.as_ref()?;
        let times = decode.used.times;
        let each = |ns| decode.ms_per_job(ns).map_or_else(|| "-".into(), |ms| format!("{ms:.2} ms"));
        Some(format!(
            "{test} per decoded token: {} read, {:.1} ms waiting for experts, {:.1} ms computing; {} reads by {} readers, each {} queued, {} read, {} placed",
            format_bytes(decode.bytes_read_per_token() as u64),
            decode.waited_ms(),
            decode.computed_ms(),
            times.jobs,
            times.readers,
            each(times.queued_ns),
            each(times.read_ns),
            each(times.placed_ns)
        ))
    }

    /// The keys `--metrics-json` adds. Those of the decode window are null without one.
    pub(super) fn metrics(&self) -> [(&'static str, Value); 13] {
        let decode = self.decode.as_ref();
        let of = |figure: fn(&Decode) -> f64| json!(decode.map(figure));
        let each = |total: fn(&ExpertUse) -> u64| json!(decode.and_then(|d| d.ms_per_job(total(&d.used))));
        [
            ("expertDecodeBytesReadPerToken", of(Decode::bytes_read_per_token)),
            ("expertDecodeWaitedMsPerToken", of(Decode::waited_ms)),
            ("expertDecodeComputedMsPerToken", of(Decode::computed_ms)),
            ("expertDecodeReads", json!(decode.map(|d| d.used.times.jobs))),
            ("expertDecodeQueuedMsPerRead", each(|used| used.times.queued_ns)),
            ("expertDecodeReadMsPerRead", each(|used| used.times.read_ns)),
            ("expertDecodePlacedMsPerRead", each(|used| used.times.placed_ns)),
            ("expertReaders", json!(self.used.times.readers)),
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
    use bfi_runtime::ExpertTimes;

    use super::*;

    fn run(asked: u64, hits: u64, bytes_read: u64, tokens: usize) -> ExpertRun {
        let used =
            ExpertUse { budget_bytes: 8 << 20, token_bytes: 2 << 20, asked, hits, bytes_read, peak_bytes: 6 << 20, ..ExpertUse::default() };
        ExpertRun { used, tokens, decode: None }
    }

    #[test]
    fn a_decoded_tokens_time_is_what_it_waited_and_what_it_computed() {
        let times = ExpertTimes { waited_ns: 600_000_000, queued_ns: 4_000_000, read_ns: 16_000_000, placed_ns: 2_000_000, jobs: 8, readers: 3 };
        let used = ExpertUse { bytes_read: 4 << 20, times, ..ExpertUse::default() };
        let read = ExpertRun { used, tokens: 9, decode: Some(Decode { used, forwards: 2, secs: 1.0 }) };
        assert_eq!(
            read.decode_line("tg2").unwrap(),
            "tg2 per decoded token: 2.00 MiB read, 300.0 ms waiting for experts, 200.0 ms computing; 8 reads by 3 readers, each 0.50 ms queued, 2.00 ms read, 0.25 ms placed"
        );
        let metrics: std::collections::BTreeMap<_, _> = read.metrics().into();
        let of = |key: &str| metrics[key].as_f64().unwrap();
        assert_eq!((of("expertDecodeWaitedMsPerToken"), of("expertDecodeComputedMsPerToken")), (300.0, 200.0));
        assert_eq!((of("expertDecodeBytesReadPerToken"), of("expertDecodeReads"), of("expertReaders")), (2097152.0, 8.0, 3.0));
        assert_eq!((of("expertDecodeQueuedMsPerRead"), of("expertDecodeReadMsPerRead"), of("expertDecodePlacedMsPerRead")), (0.5, 2.0, 0.25));

        // All in memory: no time was waited, and no reader had a job.
        let used = ExpertUse { times: ExpertTimes { readers: 3, ..ExpertTimes::default() }, ..ExpertUse::default() };
        let held = ExpertRun { used, tokens: 9, decode: Some(Decode { used, forwards: 2, secs: 1.0 }) };
        let line = held.decode_line("tg2").unwrap();
        assert!(line.contains("0.0 ms waiting for experts, 500.0 ms computing") && line.ends_with("each - queued, - read, - placed"), "{line}");
        let prompt = run(8, 6, 4 << 20, 4);
        assert!(prompt.decode_line("pp4").is_none() && prompt.metrics()[0].1.is_null(), "nothing was decoded");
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
        assert!(nothing.metrics().contains(&("expertHitRate", Value::Null)), "no rate of nothing");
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
