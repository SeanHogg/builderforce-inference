//! The `Q1_0` one-token (decode) kernel: several packed weight rows · ONE `Q8_0`
//! activation row, [`PASS_ROWS`] rows per pass.
//!
//! The 1-row tile at width 1 (`x86::q8` / `neon::q8`) spends most of its instructions
//! per 32 weights on things that are not the weights: a horizontal sum of the integer
//! dot, a scalar FMA that every next sub-block waits on, and the per-token index math.
//! A pass here shares all of that across [`PASS_ROWS`] rows:
//! - each activation sub-block is loaded once and dotted with every row of the pass;
//! - the weight bits expand straight to a byte mask (shuffle + bit test) and the dot
//!   sums the activations under the mask, `S = Σ_set y`; then `Σ w·y = 2S − Σy` with the
//!   activation sums `Σy` computed once per activation row ([`act_sums`], by the
//!   matmul caller, so every task and chunk of the call shares them);
//! - the pass's per-row integer dots reduce together (one transposing tree, one vector
//!   per pass), and the f32 accumulators of all its rows live in one vector, so the FMA
//!   chain of each row runs beside the others instead of serially.
//!
//! Numerics: every row runs `acc = fma(d_w · d_y, Σ w·y, acc)` per 32-weight sub-block
//! in order, with the exact integer `Σ w·y` — the same IEEE operations, lane by lane, as
//! the 1-row tile, so a decode row equals the prefill tile (and group) bit for bit.

use super::act::BlockQ8_0;
use super::{Q1_0_BLOCK_BYTES, Q1_0_BLOCK_ELEMS};

/// Rows of one pass (one f32 vector lane per row on AVX2, two vectors on NEON).
pub(crate) const PASS_ROWS: usize = 8;

/// `Q8_0` activation blocks per `Q1_0` weight block.
pub(crate) const SUBS: usize = Q1_0_BLOCK_ELEMS / super::act::QK8_0;

/// `out.len()` packed `Q1_0` rows (`rows`, equal lengths of whole blocks, back to back) ·
/// the one quantized activation row `xs` (at least the rows' block count · [`SUBS`]),
/// whose per-block sums are `ysum` ([`act_sums`] of `xs`).
pub type RowsFn = fn(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32]);

/// `out[i] = Σ xs[i].qs`: the activation sums every [`RowsFn`] takes, computed once per
/// activation row.
pub(crate) fn act_sums(xs: &[BlockQ8_0], out: &mut [i32]) {
    debug_assert_eq!(xs.len(), out.len());
    for (s, y) in out.iter_mut().zip(xs) {
        *s = y.qs.iter().map(|&q| i32::from(q)).sum();
    }
}

/// The per-thread buffer the matmul caller keeps [`act_sums`] in (`crate::scratch`).
pub(crate) fn sums_scratch() -> &'static crate::scratch::Slot<i32> {
    thread_local! {
        static YSUM: std::cell::Cell<Vec<i32>> = const { std::cell::Cell::new(Vec::new()) };
    }
    &YSUM
}

/// One ISA's pass: rows `rows[r]` (each `xs.len() / SUBS` whole blocks) · `xs`, whose
/// per-block activation sums are `ysum`. Returns each row's dot.
pub(crate) type PassFn<'a> = &'a dyn Fn(&[&[u8]; PASS_ROWS], &[i32], &[BlockQ8_0]) -> [f32; PASS_ROWS];

/// The shared driver of every ISA's [`RowsFn`]: check the shape and run `pass` over the
/// rows [`PASS_ROWS`] at a time. A short last pass repeats its last row in the unused
/// slots (their results are dropped), so every pass is full width and no tail kernel
/// exists.
pub(crate) fn drive(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32], pass: PassFn<'_>) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let rb = rows.len() / n;
    let nb = rb / Q1_0_BLOCK_BYTES;
    assert!(
        rows.len() == n * rb && rb == nb * Q1_0_BLOCK_BYTES && xs.len() >= nb * SUBS && ysum.len() >= nb * SUBS,
        "q1_0 rows shape: {} B for {n} rows ({Q1_0_BLOCK_BYTES} B blocks), {} act blocks, {} sums",
        rows.len(),
        xs.len(),
        ysum.len()
    );
    let (xs, ysum) = (&xs[..nb * SUBS], &ysum[..nb * SUBS]);
    let row = |i: usize| &rows[i * rb..(i + 1) * rb];
    for (p, out) in out.chunks_mut(PASS_ROWS).enumerate() {
        let r0 = p * PASS_ROWS;
        let last = out.len() - 1;
        let pass_rows: [&[u8]; PASS_ROWS] = core::array::from_fn(|r| row(r0 + r.min(last)));
        let got = pass(&pass_rows, ysum, xs);
        out.copy_from_slice(&got[..out.len()]);
    }
}

/// The portable reference every ISA's pass must equal bit for bit: per row, per
/// sub-block in order, `acc = fma(d_w · d_y, Σ w·y, acc)` with `w = +1` where the bit is
/// set and `−1` where clear (`bfi_gguf::vec_dot_q1_0`'s meaning).
#[cfg(test)]
pub(crate) fn reference(rows: &[u8], xs: &[BlockQ8_0], out: &mut [f32]) {
    let rb = rows.len() / out.len();
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(rb)) {
        let mut acc = 0.0f32;
        for (b, blk) in row.chunks_exact(Q1_0_BLOCK_BYTES).enumerate() {
            let dw = bfi_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for s in 0..SUBS {
                let y = &xs[SUBS * b + s];
                let v: i32 = (0..super::act::QK8_0)
                    .map(|k| {
                        let i = super::act::QK8_0 * s + k;
                        let q = i32::from(y.qs[k]);
                        if (blk[2 + i / 8] >> (i % 8)) & 1 != 0 { q } else { -q }
                    })
                    .sum();
                acc = (dw * y.d).mul_add(v as f32, acc);
            }
        }
        *o = acc;
    }
}
