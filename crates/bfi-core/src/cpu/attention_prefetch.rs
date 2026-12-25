//! Software prefetch of the K/V rows a decode's attention reads
//! ([`super::attention::attend`]): one head's rows are a page apart.

/// Keys ahead [`prefetch_ahead`] fetches. Measured at 8 threads (ctx 4096, F32, t = 1):
/// 4 ahead 0.80x, 8 0.83x, 16 0.82x the time without.
pub(super) const PREFETCH_KEYS: usize = 4;
/// Fewest keys a unit must see to prefetch: below this a head's rows stay cached between
/// steps (ctx 70 and 512 measured no gain), and the hints would only cost instructions.
pub(super) const PREFETCH_MIN_KEYS: usize = 1024;

/// While on key `s` of a run ending at `end`, prefetch the row of key `s + PREFETCH_KEYS`
/// (called only for units that see [`PREFETCH_MIN_KEYS`] keys or more)
/// (K/V head `h` of `hkv`, `row_len` elements a row) into L1. One head's consecutive
/// keys are `hkv × row` apart, a 4 KiB page each for an F32 head of 128 at 8 heads, and
/// the hardware prefetcher does not cross pages; a hint changes no value.
#[inline(always)]
pub(super) fn prefetch_ahead<T>(rows: &[T], (s, end, hkv, h): (usize, usize, usize, usize), row_len: usize) {
    if s + PREFETCH_KEYS >= end {
        return;
    }
    let row = (s + PREFETCH_KEYS) * hkv + h;
    #[cfg(target_arch = "x86_64")]
    if let Some(r) = rows.get(row * row_len..(row + 1) * row_len) {
        let step = (64 / std::mem::size_of::<T>().max(1)).max(1);
        for line in r.chunks(step) {
            // SAFETY: `_mm_prefetch` is a hint: it never faults and writes nothing; the
            // address is inside `rows`.
            unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(line.as_ptr().cast()) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (rows, row, row_len);
}
