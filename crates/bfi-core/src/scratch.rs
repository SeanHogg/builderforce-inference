//! Per-thread reusable buffers for the hot paths (matmul activations, prefill columns,
//! group repacks, attention scores), so a steady-state forward pass does not allocate.
//!
//! Each buffer is a `thread_local!` `Cell<Vec<T>>` owned by its caller's module. [`with`]
//! TAKES the Vec out of the cell for the call and puts it back afterwards, so a nested or
//! re-entrant use on the same thread (rayon work stealing) just starts from an empty Vec
//! instead of panicking on a double borrow. A buffer larger than [`RETAIN_BYTES`] is
//! dropped after the call rather than kept, so one large prefill does not pin its peak
//! memory on every thread for the life of the process.

use std::cell::Cell;
use std::thread::LocalKey;

/// Largest buffer kept between calls (bytes).
pub(crate) const RETAIN_BYTES: usize = 16 << 20;

/// The per-thread buffer type [`with`] borrows.
pub(crate) type Slot<T> = LocalKey<Cell<Vec<T>>>;

/// Bytes of a cache line, and of the widest vector a kernel loads.
pub(crate) const LINE: usize = 64;

/// Where the first whole line of `buf` starts. A buffer [`LINE`] bytes longer than its data
/// holds the data from there, and no line-sized load of it crosses two lines.
pub(crate) fn line_start<T>(buf: &[T]) -> usize {
    buf.as_ptr().align_offset(LINE).min(LINE / std::mem::size_of::<T>())
}

/// Run `f` on `slot`'s buffer resized to `len` elements. Entry contents are UNSPECIFIED
/// (a previous caller's values, `fill` past them): every caller overwrites all of it.
pub(crate) fn with<T: Copy, R>(
    slot: &'static Slot<T>,
    len: usize,
    fill: T,
    f: impl FnOnce(&mut [T]) -> R,
) -> R {
    let mut buf = slot.with(Cell::take);
    buf.resize(len, fill);
    let out = f(&mut buf);
    if buf.capacity() * std::mem::size_of::<T>() <= RETAIN_BYTES {
        slot.with(|c| c.set(buf));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static BUF: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    }

    #[test]
    fn the_buffer_is_resized_and_reused_on_each_call() {
        let p0 = with(&BUF, 64, 7, |b| {
            assert_eq!(b.len(), 64);
            b.as_ptr() as usize
        });
        let p1 = with(&BUF, 32, 1, |b| {
            assert_eq!(b.len(), 32);
            b.as_ptr() as usize
        });
        assert_eq!(p0, p1, "the allocation is reused");
    }

    #[test]
    fn nested_use_on_one_thread_gets_its_own_buffer() {
        with(&BUF, 4, 1, |outer| {
            outer.fill(1);
            with(&BUF, 4, 2, |inner| inner.fill(3));
            assert_eq!(outer, &[1u32; 4][..], "the inner call had its own buffer");
        });
    }

    #[test]
    fn a_buffer_over_the_retain_cap_is_not_kept() {
        let n = RETAIN_BYTES / 4 + 1;
        with(&BUF, n, 0, |_| ());
        let kept = BUF.with(|c| {
            let v = c.take();
            let cap = v.capacity();
            c.set(v);
            cap
        });
        assert!(kept * 4 <= RETAIN_BYTES, "kept {kept} elements");
    }
}
