//! Bench only: thread time in the expand and the repack, and the expand scratch.
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
pub const R: Ordering = Ordering::Relaxed;
pub static EXPAND: AtomicU64 = AtomicU64::new(0);
pub static REPACK: AtomicU64 = AtomicU64::new(0);
pub static SCRATCH: AtomicU64 = AtomicU64::new(0);
thread_local!(static MAX: Cell<usize> = const { Cell::new(0) });
pub fn peak(n: usize) {
    MAX.with(|m| {
        if n > m.get() {
            SCRATCH.fetch_add((n - m.get()) as u64, R);
            m.set(n);
        }
    });
}
