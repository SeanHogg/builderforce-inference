//! A weight stored as interleaved 16-row groups (`simd::layout`) instead of GGUF rows:
//! [`crate::Storage::Interleaved`].
//!
//! It is the only resident copy of the weight, the same size as its GGUF rows but for the
//! last group, which is filled up with zero rows. Every group is written once, straight
//! from the source rows, in parallel; the buffer starts as untouched zero pages.

use std::fmt;
use std::ops::Range;

use crate::par;
use crate::simd::layout::{self, GroupRows, LayoutKernel, LAYOUT_ROWS};
use crate::tensor::Pin;

/// Alignment of the first group: a cache line.
const LINE: usize = 64;

/// See the module doc. `pin` is declared before `buf`, so a lock is released before its
/// buffer is freed.
pub struct Interleaved {
    kernel: &'static LayoutKernel,
    n_rows: usize,
    /// Blocks per row.
    blocks: usize,
    pin: Pin,
    buf: Vec<u8>,
    /// Where the first group starts in `buf`.
    start: usize,
}

impl Interleaved {
    /// The `n_out` GGUF rows `bytes` (`n_in` values each, type `type_id`) interleaved, or
    /// `None` when this weight stays in GGUF rows: no layout for the type on this CPU, rows
    /// that are not whole blocks, or too few rows to fill a group.
    pub(crate) fn for_weight(type_id: u32, bytes: &[u8], n_out: usize, n_in: usize) -> Option<Self> {
        let kernel = layout::of_type(type_id)?;
        let l = kernel.layout;
        let fits = n_out >= LAYOUT_ROWS && n_in > 0 && n_in.is_multiple_of(l.block_elems);
        fits.then(|| Self::new(kernel, bytes, n_out, n_in / l.block_elems))
    }

    fn new(kernel: &'static LayoutKernel, bytes: &[u8], n_rows: usize, blocks: usize) -> Self {
        let l = kernel.layout;
        let row = blocks * l.block_bytes;
        assert_eq!(bytes.len(), n_rows * row, "interleaved: {n_rows} rows of {row} B");
        let mut out = Self::zeroed(kernel, n_rows, blocks);
        let zero = vec![0u8; if n_rows.is_multiple_of(LAYOUT_ROWS) { 0 } else { row }];
        let (group, start, len) = (LAYOUT_ROWS * row, out.start, out.n_bytes());
        par::for_each_chunk_at_load(&mut out.buf[start..start + len], group, |g, dst| {
            let rows: GroupRows<'_> = core::array::from_fn(|k| match LAYOUT_ROWS * g + k {
                r if r < n_rows => &bytes[r * row..(r + 1) * row],
                _ => &zero[..],
            });
            l.write_group(&rows, dst);
        });
        out.pin = Pin::new(bfi_gguf::lock_if_requested(out.groups()));
        out
    }

    /// Room for the groups, line-aligned.
    fn zeroed(kernel: &'static LayoutKernel, n_rows: usize, blocks: usize) -> Self {
        let len = n_rows.div_ceil(LAYOUT_ROWS) * blocks * kernel.layout.group_bytes();
        #[cfg(target_os = "linux")]
        if std::env::var_os("BFI_EXP_HUGE").is_some() && len >= 4 << 20 {
            const HUGE: usize = 2 << 20;
            extern "C" {
                fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
            }
            let mut buf = vec![0u8; len + HUGE];
            let start = buf.as_ptr().align_offset(HUGE).min(HUGE);
            // SAFETY: whole pages of this buffer; MADV_HUGEPAGE changes no byte.
            let r = unsafe { madvise(buf.as_mut_ptr().add(start), len / HUGE * HUGE, 14) };
            assert_eq!(r, 0, "madvise");
            return Self { kernel, n_rows, blocks, pin: Pin::NONE, buf, start };
        }
        let buf = vec![0u8; len + LINE];
        let start = buf.as_ptr().align_offset(LINE).min(LINE);
        Self { kernel, n_rows, blocks, pin: Pin::NONE, buf, start }
    }

    pub(crate) fn kernel(&self) -> &'static LayoutKernel {
        self.kernel
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// GGUF bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.blocks * self.kernel.layout.block_bytes
    }

    /// Bytes stored, the last group's padding included.
    pub fn n_bytes(&self) -> usize {
        self.n_rows.next_multiple_of(LAYOUT_ROWS) * self.row_bytes()
    }

    /// Bytes of whole pages held locked (`BFI_MLOCK`).
    pub fn locked_len(&self) -> usize {
        self.pin.locked_len()
    }

    fn groups(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.n_bytes()]
    }

    /// Group `g`: rows `16g..16g + 16`.
    pub(crate) fn group(&self, g: usize) -> &[u8] {
        let len = LAYOUT_ROWS * self.row_bytes();
        &self.groups()[g * len..(g + 1) * len]
    }

    /// The GGUF bytes of `rows` into `out`.
    pub fn copy_rows(&self, rows: Range<usize>, out: &mut [u8]) {
        assert!(rows.end <= self.n_rows && out.len() == rows.len() * self.row_bytes(), "interleaved: rows {rows:?} of {} into {} B", self.n_rows, out.len());
        for (r, o) in rows.zip(out.chunks_exact_mut(self.row_bytes())) {
            self.kernel.layout.read_row(self.group(r / LAYOUT_ROWS), r % LAYOUT_ROWS, o);
        }
    }
}

/// A clone owns a new, unlocked buffer with its own alignment.
impl Clone for Interleaved {
    fn clone(&self) -> Self {
        let mut c = Self::zeroed(self.kernel, self.n_rows, self.blocks);
        let (start, len) = (c.start, c.n_bytes());
        c.buf[start..start + len].copy_from_slice(self.groups());
        c
    }
}

impl fmt::Debug for Interleaved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interleaved")
            .field("ggml_id", &self.kernel.layout.type_id)
            .field("n_rows", &self.n_rows)
            .field("n_bytes", &self.n_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "interleaved_tests.rs"]
mod tests;
