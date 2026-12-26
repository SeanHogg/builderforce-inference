//! Throwaway: time per part of a prefill's attention, summed over the workers.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;
pub(super) const NAMES: [&str; 10] = ["wall", "units", "setup", "score", "softmax", "add", "alloc", "pairs", "build", "loop"];
pub(super) static T: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| std::env::var("ATTNPROF").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
pub(super) fn now() -> Option<Instant> {
    (mode() > 0).then(Instant::now)
}
pub(super) fn add(i: usize, t: Option<Instant>) {
    if let Some(t) = t {
        T[i].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}
#[inline(always)]
pub(super) fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    return unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(not(target_arch = "x86_64"))]
    0
}
pub(super) fn done(tq: usize, threads: usize, t: Option<Instant>) {
    if t.is_none() || tq < 32 {
        T.iter().for_each(|a| a.store(0, Relaxed));
        return;
    }
    add(0, t);
    if CALLS.fetch_add(1, Relaxed) % 28 == 27 {
        let v: Vec<String> = T.iter().zip(NAMES).map(|(a, n)| format!("{n}={}", a.swap(0, Relaxed))).collect();
        eprintln!("ATT mode={} tq={tq} threads={threads} {}", mode(), v.join(" "));
    }
}
