//! Software prefetch for the decode-rows passes (`super::decode_rows`).
//!
//! A pass reads [`PASS_ROWS`](super::decode_rows::PASS_ROWS) packed rows side by side: eight
//! streams one row (a few hundred bytes to a few KB) apart, each ending where the next
//! one began. A hardware stream prefetcher follows a sequential reader well and this
//! pattern badly (several streams share one 4 KiB page, and every pass starts eight new
//! ones), while the bytes the NEXT pass reads are one contiguous run. So each block step
//! of a pass hints the same-sized step of the next pass's run ([`Ahead::fetch`]), in
//! address order, [`LEAD`] bytes further on. Hints change no value.

/// Bytes per prefetch hint (the cache line of every x86_64 and Neoverse core).
const LINE: usize = 64;

/// How far past the next pass's matching step the hints run: the step a pass hints is
/// read at the earliest an eighth of a pass later (row 7's first block), which for a
/// 288-byte `Q1_0` row is less than a memory round trip.
const LEAD: usize = 2048;

/// Hint the line at `p` into L1. Any address is allowed: a hint never faults, reads no
/// value and writes nothing.
#[inline(always)]
pub(crate) fn prefetch_line(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is baseline on x86_64, and a prefetch of any address is only a hint.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast())
    };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint on any address: it raises no fault and changes no register
    // or memory. (`_prefetch` is not stable Rust, so the one instruction is asm.)
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nomem, nostack, preserves_flags))
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// [`prefetch_line`] into L2.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn prefetch_line_l2(p: *const u8) {
    // SAFETY: as in `prefetch_line`.
    unsafe { core::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nomem, nostack, preserves_flags)) };
}

/// What a one-token kernel over interleaved groups (`super::layout`) hints at each block. It
/// reads ONE stream front to back, so the bytes to hint are the ones a fixed distance on (at a
/// task's end, the first ones of the next task or past the weight: a hint of any address is
/// harmless). A type parameter of the kernel, like [`Hint`].
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) trait StreamHint {
    /// The block of `len` bytes at `block` is about to be read.
    fn hint(block: *const u8, len: usize);
}

impl StreamHint for Off {
    #[inline(always)]
    fn hint(_block: *const u8, _len: usize) {}
}

/// 1 KiB on, into L1.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) struct Near;

impl StreamHint for Near {
    #[inline(always)]
    fn hint(block: *const u8, len: usize) {
        for l in (0..len).step_by(LINE) {
            prefetch_line(block.wrapping_add(1024 + l));
        }
    }
}

/// 16 KiB on, into L2.
#[cfg(target_arch = "aarch64")]
pub(crate) struct Far;

#[cfg(target_arch = "aarch64")]
impl StreamHint for Far {
    #[inline(always)]
    fn hint(block: *const u8, len: usize) {
        for l in (0..len).step_by(LINE) {
            prefetch_line_l2(block.wrapping_add((16 << 10) + l));
        }
    }
}

/// What a pass does at each block step about the bytes after it: hint them ([`Ahead`]) or
/// nothing ([`Off`]). A type parameter of the pass loop, so neither form tests a flag.
pub(crate) trait Hint: Copy {
    /// Step offset `off` of the current pass, `step` bytes long, is being read.
    fn fetch(&self, off: usize, step: usize);
}

/// No hints.
#[derive(Clone, Copy)]
pub(crate) struct Off;

impl Hint for Off {
    #[inline(always)]
    fn fetch(&self, _off: usize, _step: usize) {}
}

/// Hint the `len` bytes that start [`LEAD`] past `row`, up to `end`: a 1-row tile's hint,
/// one call per row.
#[inline]
pub(crate) fn fetch_row(row: *const u8, len: usize, end: *const u8) {
    row_hints(row, len, end).for_each(prefetch_line);
}

/// The addresses [`fetch_row`] hints: none past `end`'s last byte.
#[inline(always)]
fn row_hints(row: *const u8, len: usize, end: *const u8) -> impl Iterator<Item = *const u8> {
    let last = end.wrapping_sub(1);
    (0..len).step_by(LINE).map(move |l| row.wrapping_add(LEAD + l).min(last))
}

/// The run of bytes the passes after the current one read ([`Hint::fetch`]).
#[derive(Clone, Copy)]
pub(crate) struct Ahead {
    /// Where the current pass's step 0 hints: [`LEAD`] past the next pass's first byte.
    next: *const u8,
    /// The last step start whose hints stay inside the caller's rows: a thread never
    /// pulls in the bytes past its own task (another thread's work).
    last: *const u8,
}

impl Ahead {
    /// For a pass over the `pass` bytes at `rows`, in steps of `step` bytes, of rows that
    /// end at `end`.
    #[inline(always)]
    pub(crate) fn new(rows: *const u8, pass: usize, step: usize, end: *const u8) -> Self {
        Ahead { next: rows.wrapping_add(pass + LEAD), last: end.wrapping_sub(step) }
    }

    /// The first byte the step at `off` of the pass hints.
    #[inline(always)]
    fn at(&self, off: usize) -> *const u8 {
        self.next.wrapping_add(off).min(self.last)
    }
}

impl Hint for Ahead {
    /// Hint the `step` bytes that match step offset `off` of the current pass.
    #[inline(always)]
    fn fetch(&self, off: usize, step: usize) {
        let p = self.at(off);
        let mut l = 0;
        while l < step {
            prefetch_line(p.wrapping_add(l));
            l += LINE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_hint_covers_one_row_and_stops_at_the_end() {
        let buf = vec![7u8; 8 * 576];
        let end = buf.as_ptr_range().end;
        let at = |r: usize| row_hints(buf[r * 576..].as_ptr(), 576, end).map(|p| p as usize - buf.as_ptr() as usize).collect::<Vec<_>>();
        assert_eq!(at(0), (0..9).map(|l| LEAD + l * LINE).collect::<Vec<_>>(), "one row, a line at a time");
        // Row 4's hints start at 4352 and cross the end (4608); row 7's all lie past it.
        assert_eq!(at(4), [4352, 4416, 4480, 4544, 4607, 4607, 4607, 4607, 4607]);
        assert_eq!(at(7), [4607; 9]);
        fetch_row(buf[7 * 576..].as_ptr(), 576, end);
        assert!(buf.iter().all(|&v| v == 7), "a hint writes nothing");
    }

    #[test]
    fn the_steps_of_a_pass_cover_the_next_pass_in_address_order() {
        let buf = vec![0u8; 64 * 1024];
        let (p, end) = (buf.as_ptr(), buf.as_ptr_range().end);
        // `Q8_0`, 32 blocks a row: 8 × 34 bytes a step.
        let (step, pass) = (8 * 34, 8 * 34 * 32);
        let a = Ahead::new(p, pass, step, end);
        for b in 0..32 {
            assert_eq!(a.at(b * step) as usize - p as usize, pass + LEAD + b * step);
        }
        // The next pass's step 0 starts where this one's last step ended.
        assert_eq!(Ahead::new(p.wrapping_add(pass), pass, step, end).at(0), a.at(31 * step).wrapping_add(step));
    }

    #[test]
    fn regression_the_last_passes_hint_nothing_past_the_rows() {
        let buf = vec![0u8; 8 * 34 * 32];
        let (p, end) = (buf.as_ptr(), buf.as_ptr_range().end);
        let step = 8 * 34;
        let a = Ahead::new(p, buf.len(), step, end);
        for b in 0..32 {
            assert_eq!(a.at(b * step).wrapping_add(step), end, "step {b}");
            a.fetch(b * step, step);
        }
        assert!(buf.iter().all(|&v| v == 0), "a hint writes nothing");
    }
}
