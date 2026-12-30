//! The forward step a region belongs to, for work whose own rows do not say it, and the
//! elementwise shapes a crate without a backend op of its own runs on a step's pool.

use std::cell::Cell;

use super::{zip_map, Pool};

thread_local! {
    /// The tokens of the step [`in_step`] runs on this thread, 0 outside one.
    static STEP: Cell<usize> = const { Cell::new(0) };
}

/// Run `f` as part of a forward step over `n_tokens` tokens: every region it starts from this
/// thread, however few rows it covers, uses that step's pool ([`Pool::for_tokens`]). For work
/// that splits a step's rows into batches, as the experts of a layer do.
pub fn in_step<R>(n_tokens: usize, f: impl FnOnce() -> R) -> R {
    /// Also when `f` panics: the thread may serve the next request.
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            STEP.with(|s| s.set(self.0));
        }
    }
    let _outer = Restore(STEP.with(|s| s.replace(n_tokens)));
    f()
}

/// The tokens of the step a region over `n_tokens` of them belongs to: its own rows, unless
/// [`in_step`] names more.
pub(super) fn step_tokens(n_tokens: usize) -> usize {
    n_tokens.max(STEP.with(Cell::get))
}

/// [`zip_map`] on the pool of an `n_tokens`-token step, for a crate whose elementwise step
/// has no backend op.
pub fn zip_map_step<A: Sync, B: Sync, U: Send + Copy + Default>(
    n_tokens: usize,
    a: &[A],
    b: &[B],
    f: impl Fn(&A, &B) -> U + Sync + Send,
) -> Vec<U> {
    zip_map(Pool::for_tokens(n_tokens), a, b, f)
}

/// `f` on every one of `rows`, each `row_len` elements of work, on the pool of a step of as
/// many tokens as there are rows (or [`in_step`]'s): split across threads only from
/// `MIN_PAR_ELEMS` elements, as [`zip_map`]. A row's result does not depend on the split.
pub fn for_each_row_step<T: Send>(rows: &mut [T], row_len: usize, f: impl Fn(&mut T) + Sync + Send) {
    for_each_part_step(rows.len(), rows, row_len, |_, row| f(row));
}

/// `f(i, parts[i])` for every part, each `part_len` elements of work, on the pool of a step of
/// `n_tokens` tokens: for work cut by something other than tokens, as the heads of a layer are.
/// Split across threads as [`for_each_row_step`]'s rows. An `f` that calls a backend does so
/// under [`super::with_sequential`]: a part is one thread's.
pub fn for_each_part_step<T: Send>(n_tokens: usize, parts: &mut [T], part_len: usize, f: impl Fn(usize, &mut T) + Sync + Send) {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if super::parallel() && parts.len().saturating_mul(part_len) >= super::MIN_PAR_ELEMS {
        super::for_each_chunk_indexed(Pool::for_tokens(n_tokens), parts, 1, |i, part| f(i, &mut part[0]));
        return;
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    let _ = (n_tokens, part_len);
    parts.iter_mut().enumerate().for_each(|(i, part)| f(i, part));
}

#[cfg(test)]
#[path = "step_tests.rs"]
mod tests;
