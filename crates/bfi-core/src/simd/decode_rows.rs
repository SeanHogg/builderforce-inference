//! The one-token (decode) kernel for every weight format whose activation is `Q8_0`:
//! several packed weight rows · ONE `Q8_0` activation row, [`PASS_ROWS`] rows per pass.
//!
//! The 1-row tile at width 1 (`x86::q8` / `neon::q8`) spends most of its instructions
//! per 32 weights on things that are not the weights: a horizontal sum of the integer
//! dot, a scalar FMA that every next sub-block waits on, and the per-token index math.
//! A pass shares all of that across [`PASS_ROWS`] rows:
//! - each activation sub-block is loaded once and dotted with every row of the pass;
//! - the pass's per-row integer dots reduce together (one transposing tree, one vector
//!   per pass), and the f32 accumulators of all its rows live in one vector, so the FMA
//!   chain of each row runs beside the others instead of serially.
//!
//! This module is the format-independent part: the shape ([`Format`], registry data),
//! the driver every ISA's pass runs under ([`drive`]), and the activation sums
//! ([`act_sums`]) a format may ask for. Each format supplies only its per-ISA 8-row
//! pass (`x86::decode_rows`, `neon::decode_rows`), registered in the table's
//! `decode_rows` as a [`DecodeRows`]. `Q1_0` asks for the sums (`Σ w·y = 2·Σ_set y − Σy`);
//! a format that does not ([`Q8_0`]) never has them computed or read.
//!
//! Numerics: every row runs `acc = fma(d_w · d_y, Σ w·y, acc)` per 32-weight sub-block
//! in order, with the exact integer `Σ w·y` — the same IEEE operations, lane by lane, as
//! the 1-row tile, so a decode row equals the prefill tile (and group) bit for bit.

use super::act::{BlockQ8_0, QK8_0};

/// Rows of one pass (one f32 vector lane per row on AVX2, two vectors on NEON).
pub(crate) const PASS_ROWS: usize = 8;

/// The shape of one weight format's block, as the decode driver and passes read it.
/// Every format here is "an f16 scale at byte 0, then [`Format::subs`] groups of codes
/// for 32 weights each (one `Q8_0` activation block per group)".
pub(crate) struct Format {
    pub type_id: u32,
    /// The name panics and test cases print.
    pub name: &'static str,
    pub block_bytes: usize,
    /// 32-weight sub-blocks per block.
    pub subs: usize,
    /// Byte offset of sub-block 0's codes in a block.
    pub codes: usize,
    /// Code bytes per sub-block.
    pub sub_bytes: usize,
    /// Whether the pass reads the per-block activation sums ([`act_sums`]).
    pub sums: bool,
}

impl Format {
    /// Byte offset of sub-block `s`'s codes in block `b` of a row.
    #[inline(always)]
    pub(crate) const fn codes_at(&self, b: usize, s: usize) -> usize {
        b * self.block_bytes + self.codes + s * self.sub_bytes
    }
}

/// `Q1_0`: 128 sign bits (4 bytes per 32 weights); its passes need `Σy`.
pub(crate) const Q1_0: Format = Format {
    type_id: bfi_gguf::TYPE_Q1_0,
    name: "q1_0",
    block_bytes: bfi_gguf::BLOCK_Q1_0_BYTES,
    subs: bfi_gguf::QK1_0 / QK8_0,
    codes: 2,
    sub_bytes: QK8_0 / 8,
    sums: true,
};

/// `Q8_0`: 32 signed byte codes; its passes dot the codes directly (no `Σy`).
pub(crate) const Q8_0: Format = Format {
    type_id: bfi_gguf::TYPE_Q8_0,
    name: "q8_0",
    block_bytes: bfi_gguf::BLOCK_Q8_0_BYTES,
    subs: 1,
    codes: 2,
    sub_bytes: QK8_0,
    sums: false,
};

/// `out.len()` packed rows (`rows`, equal lengths of whole blocks, back to back) · the
/// one quantized activation row `xs` (at least the rows' block count · `subs`). `ysum`
/// is [`act_sums`] of `xs` when the entry's [`Format::sums`] is set, else ignored (it
/// may be empty).
pub type RowsFn = fn(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32]);

/// One `decode_rows` registry entry: a format and the table's kernel for it.
pub(crate) struct DecodeRows {
    pub format: &'static Format,
    pub rows: RowsFn,
}

/// One ISA's pass of one format, as a table registers it ([`entry`]).
pub(crate) trait Pass {
    const FORMAT: &'static Format;
    /// Rows `rows[r]` (each `xs.len() / subs` whole blocks of [`Pass::FORMAT`]) · `xs`,
    /// whose per-block activation sums are `ysum` (`xs.len()` of them for a
    /// [`Format::sums`] format, else empty). Returns each row's dot.
    /// SAFETY (caller): the CPU has the features the implementing table requires.
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS];
}

/// The `decode_rows` registry entry of pass `P`.
///
/// # Safety
///
/// The entry calls [`Pass::pass`] with no further check: install it only in a table
/// that is selected after the CPU features `P` requires were detected.
pub(crate) const unsafe fn entry<P: Pass>() -> DecodeRows {
    DecodeRows { format: P::FORMAT, rows: run::<P> }
}

fn run<P: Pass>(rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32]) {
    // SAFETY: an entry sits only in a table that is installed after its features were
    // detected; `drive` hands the pass the shape [`Pass::pass`] takes.
    drive(P::FORMAT, rows, xs, ysum, out, &|r, ysum, xs| unsafe { P::pass(r, ysum, xs) })
}

/// The eight rows' little-endian f16 scale bits at byte `off`, four per `u64` (rows
/// 0..4 in `.0`, 4..8 in `.1`, row `r` in bits `16·(r % 4)..`): what every ISA's pass
/// moves into one vector and widens (F16C `cvtph`, NEON `fcvtl`) instead of gathering
/// the halves through a stack array, whose wide reload cannot be store-forwarded.
/// SAFETY (caller): 2 readable bytes at every `ptr[r] + off`.
#[inline(always)]
pub(crate) unsafe fn pack_scales(ptr: &[*const u8; PASS_ROWS], off: usize) -> (u64, u64) {
    // SAFETY: the caller guarantees the 2 scale bytes of every row.
    let h = |r: usize| u64::from(u16::from_le_bytes(unsafe { ptr[r].add(off).cast::<[u8; 2]>().read_unaligned() }));
    let four = |r0: usize| h(r0) | (h(r0 + 1) << 16) | (h(r0 + 2) << 32) | (h(r0 + 3) << 48);
    (four(0), four(4))
}

/// `out[i] = Σ xs[i].qs`: the activation sums a [`Format::sums`] kernel takes, computed
/// once per activation row.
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

/// One ISA's pass: rows `rows[r]` (each `xs.len() / subs` whole blocks) · `xs`, whose
/// per-block activation sums are `ysum` (`xs.len()` of them for a [`Format::sums`]
/// format, else empty). Returns each row's dot.
pub(crate) type PassFn<'a> = &'a dyn Fn(&[&[u8]; PASS_ROWS], &[i32], &[BlockQ8_0]) -> [f32; PASS_ROWS];

/// The shared driver of every format's and ISA's [`RowsFn`]: check the shape against
/// `fmt` and run `pass` over the rows [`PASS_ROWS`] at a time. A short last pass
/// repeats its last row in the unused slots (their results are dropped), so every pass
/// is full width and no tail kernel exists.
pub(crate) fn drive(fmt: &Format, rows: &[u8], xs: &[BlockQ8_0], ysum: &[i32], out: &mut [f32], pass: PassFn<'_>) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let rb = rows.len() / n;
    let nb = rb / fmt.block_bytes;
    let n_act = nb * fmt.subs;
    assert!(
        rows.len() == n * rb && rb == nb * fmt.block_bytes && xs.len() >= n_act && (!fmt.sums || ysum.len() >= n_act),
        "{} rows shape: {} B for {n} rows ({} B blocks), {} act blocks, {} sums",
        fmt.name,
        rows.len(),
        fmt.block_bytes,
        xs.len(),
        ysum.len()
    );
    let xs = &xs[..n_act];
    let ysum: &[i32] = if fmt.sums { &ysum[..n_act] } else { &[] };
    let row = |i: usize| &rows[i * rb..(i + 1) * rb];
    for (p, out) in out.chunks_mut(PASS_ROWS).enumerate() {
        let r0 = p * PASS_ROWS;
        let last = out.len() - 1;
        let pass_rows: [&[u8]; PASS_ROWS] = core::array::from_fn(|r| row(r0 + r.min(last)));
        let got = pass(&pass_rows, ysum, xs);
        out.copy_from_slice(&got[..out.len()]);
    }
}
