//! The multi-row one-token (decode) kernel: packed weight rows · ONE quantized activation
//! row, [`PASS_ROWS`] rows per pass, for the formats over `Q8_0` activations a table
//! registers (`Q1_0`, `Q8_0`). A format without an entry decodes on its 1-row tile.
//!
//! A pass shares across its rows what a 1-row tile pays per row: each activation block is
//! loaded once, the rows' integer dots reduce together (one transposing tree), and the
//! rows' float accumulators sit in vectors, so their FMA chains run side by side. The cost
//! is the read order: the rows of a GGUF weight lie one after another, so a pass reads
//! eight streams at once. The K-quants have no entry: their tiles read one row after
//! another. Measured for `Q4_K` and `Q6_K` (Qwen3-0.6B Q4_K_M, pass against tile, CI run
//! 51721454556, ranges apart) on the AVX-512 VNNI table (AMD EPYC 9V74, 26.6 against 60.2
//! tok/s) and the i8mm table (Neoverse N2, 60.9 against 64.4). Not measured: `Q5_K`, and
//! the AVX2, AVX-VNNI, `dotprod`-only and baseline NEON tables.
//!
//! This module is the format-independent part: the shape ([`Format`], registry data), the
//! activations a pass reads ([`DecodeActs`]), the driver every ISA's pass runs under
//! ([`drive`]), and the activation sums ([`act_sums`]) a format may ask for. Each format
//! supplies only its per-ISA 8-row pass loop (a [`Body`]: `x86::decode_rows`,
//! `neon::decode_rows`), which a table registers compiled under one target-feature set
//! ([`Features`], declared once per set by [`pass_features!`]) as the [`Pass`]
//! [`On`]`<F, B>`, in its `decode_rows` as a [`DecodeRows`]. `Q1_0` asks for the sums
//! (`Σ w·y = 2·Σ_set y − Σy`); a format that does not never has them computed or read.
//!
//! Numerics: a row runs `acc = fma(d_w · d_y, Σ w·y, acc)` per 32-weight sub-block in
//! order, with the exact integer `Σ w·y`: the same IEEE operations, lane by lane, as the
//! 1-row tile, so a decode row equals the prefill tile (and group) bit for bit.

use core::marker::PhantomData;

use super::act::{BlockQ8K, BlockQ8_0, QK8_0};
use super::ahead::{Ahead, Hint, Off};

/// Rows of one pass (one f32 vector lane per row on AVX2, two vectors on NEON).
pub(crate) const PASS_ROWS: usize = 8;

/// The shape of one weight format's block, as the decode driver and passes read it:
/// an f16 scale `d` at byte [`Format::scale`] and [`Format::subs`] sub-blocks of 32
/// codes, one `Q8_0` activation block each.
pub(crate) struct Format {
    pub type_id: u32,
    /// The name panics and test cases print.
    pub name: &'static str,
    pub block_bytes: usize,
    /// 32-weight sub-blocks (one `Q8_0` activation block each) per block.
    pub subs: usize,
    /// Byte offset of the block's f16 scale `d`.
    pub scale: usize,
    /// Byte offset of sub-block 0's codes in a block.
    pub codes: usize,
    /// Code bytes per sub-block.
    pub sub_bytes: usize,
    /// Whether the pass reads the per-block activation sums ([`act_sums`]).
    pub sums: bool,
}

impl Format {
    /// Bytes one block step of a pass reads: one block of every row.
    #[inline(always)]
    pub(crate) const fn pass_step(&self) -> usize {
        PASS_ROWS * self.block_bytes
    }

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
    scale: 0,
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
    scale: 0,
    codes: 2,
    sub_bytes: QK8_0,
    sums: false,
};

/// The one activation row of a decode, as the passes read it.
#[derive(Clone, Copy)]
pub(crate) struct DecodeActs<'a> {
    /// For a K-quant's rows ([`super::Kernels::decode_streams`]); empty when no such type decodes.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub q8k: &'a [BlockQ8K],
    pub q8_0: &'a [BlockQ8_0],
    /// [`act_sums`] of `q8_0` when a [`Format::sums`] entry reads them, else empty.
    pub q8_0_sums: &'a [i32],
}

/// `out.len()` packed rows (`rows`, equal lengths of whole blocks, back to back) · the
/// one quantized activation row in `acts` (at least the
/// rows' block count · `subs` blocks). `acts.q8_0_sums` is [`act_sums`] of `acts.q8_0`
/// when the entry's [`Format::sums`] is set, else ignored (it may be empty).
pub(crate) type RowsFn = fn(rows: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]);

/// [`RowsFn`] that also hints the passes ahead, up to `end`: where the bytes the caller's
/// task goes on to read end (a hint past `rows` reads nothing).
pub(crate) type AheadFn = fn(rows: &[u8], acts: &DecodeActs<'_>, end: *const u8, out: &mut [f32]);

/// One `decode_rows` registry entry: a format and the table's kernels for it, without and
/// with prefetch hints (the same bits).
pub(crate) struct DecodeRows {
    pub format: &'static Format,
    pub rows: RowsFn,
    pub rows_ahead: AheadFn,
}

/// One ISA's pass of one format, as a table registers it ([`entry`]).
pub(crate) trait Pass {
    const FORMAT: &'static Format;
    /// Rows `rows[r]` (each `xs.len() / subs` whole blocks of [`Pass::FORMAT`]) · `xs`,
    /// whose per-block activation sums are `ysum` (`xs.len()` of them for a
    /// [`Format::sums`] format, else empty), calling `hint` at every block step. Returns
    /// each row's dot.
    /// SAFETY (caller): the CPU has the features the implementing table requires.
    unsafe fn pass_hinted<H: Hint>(args: PassArgs<'_, H>) -> [f32; PASS_ROWS];

    /// [`Pass::pass_hinted`] without hints.
    /// SAFETY (caller): as [`Pass::pass_hinted`].
    #[inline(always)]
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[BlockQ8_0]) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { Self::pass_hinted(PassArgs { rows, ysum, xs, hint: Off }) }
    }
}

/// One ISA's pass loop of one format, with no target features of its own: an
/// `#[inline(always)]` body that compiles inside the [`Features`] wrapper it runs under,
/// so its intrinsics (and its helpers') take that wrapper's features.
pub(crate) trait Body {
    const FORMAT: &'static Format;
    /// [`Pass::pass_hinted`]'s computation over its operands.
    /// SAFETY (caller): the calling function has the features the loop's instructions
    /// need, plus [`Pass::pass`]'s shape.
    unsafe fn body<H: Hint>(args: PassArgs<'_, H>) -> [f32; PASS_ROWS];
}

/// One pass's operands ([`Pass::pass_hinted`]'s), as a [`Features`] set hands them to the loop.
pub(crate) struct PassArgs<'a, H> {
    pub rows: &'a [&'a [u8]; PASS_ROWS],
    pub ysum: &'a [i32],
    pub xs: &'a [BlockQ8_0],
    /// Called once per block step ([`Format::pass_step`] bytes).
    pub hint: H,
}

/// A target-feature set a [`Body`] is compiled under (declared by [`pass_features!`]).
pub(crate) trait Features {
    /// `B::body` inside a function with this set's features enabled.
    /// SAFETY (caller): the CPU has the features, plus [`Pass::pass`]'s shape.
    unsafe fn run<B: Body, H: Hint>(args: PassArgs<'_, H>) -> [f32; PASS_ROWS];
}

/// The pass of loop `B` compiled under feature set `F`: every table's [`Pass`].
pub(crate) struct On<F, B>(PhantomData<(F, B)>);

impl<F: Features, B: Body> Pass for On<F, B> {
    const FORMAT: &'static Format = B::FORMAT;
    /// SAFETY (caller): the CPU has `F`'s features (the table holding the entry is
    /// installed only after they were detected), plus [`Pass::pass`]'s shape.
    unsafe fn pass_hinted<H: Hint>(args: PassArgs<'_, H>) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { F::run::<B, H>(args) }
    }
}

/// `pass_features!($set => $run, "features")` makes `$set` a [`Features`] set: its `run`
/// calls `$run`, a free function with `#[target_feature(enable = "features")]` (none for
/// a baseline set) whose whole body is `B::body`, so the loop and every
/// `#[inline(always)]` helper in it compile with those features on. The one forwarder
/// per set, written once here: `#[target_feature]` never goes on a trait method, nor
/// together with `#[inline(always)]`. Only the ISAs with a decode-rows table declare sets.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! pass_features {
    ($set:ty => $run:ident $(, $features:literal)?) => {
        /// SAFETY (caller): the CPU has the set's features, plus the pass's shape.
        $(#[target_feature(enable = $features)])?
        unsafe fn $run<B: $crate::simd::decode_rows::Body, H: $crate::simd::ahead::Hint>(
            a: $crate::simd::decode_rows::PassArgs<'_, H>,
        ) -> [f32; $crate::simd::decode_rows::PASS_ROWS] {
            // SAFETY: forwarded from the caller.
            unsafe { B::body(a) }
        }

        impl $crate::simd::decode_rows::Features for $set {
            #[inline(always)]
            unsafe fn run<B: $crate::simd::decode_rows::Body, H: $crate::simd::ahead::Hint>(
                args: $crate::simd::decode_rows::PassArgs<'_, H>,
            ) -> [f32; $crate::simd::decode_rows::PASS_ROWS] {
                // SAFETY: forwarded from the caller.
                unsafe { $run::<B, H>(args) }
            }
        }
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use pass_features;

/// The `decode_rows` registry entry of pass `P`.
///
/// # Safety
///
/// The entry calls [`Pass::pass`] with no further check: install it only in a table
/// that is selected after the CPU features `P` requires were detected.
pub(crate) const unsafe fn entry<P: Pass>() -> DecodeRows {
    DecodeRows { format: P::FORMAT, rows: run::<P>, rows_ahead: run_ahead::<P> }
}

fn run<P: Pass>(rows: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]) {
    // SAFETY: an entry sits only in a table that is installed after its features were
    // detected; `drive` hands the pass the shape [`Pass::pass`] takes.
    drive(P::FORMAT, rows, acts.q8_0, acts.q8_0_sums, out, &|r, ysum, xs| unsafe { P::pass(r, ysum, xs) })
}

fn run_ahead<P: Pass>(rows: &[u8], acts: &DecodeActs<'_>, end: *const u8, out: &mut [f32]) {
    drive(P::FORMAT, rows, acts.q8_0, acts.q8_0_sums, out, &|r, ysum, xs| {
        // A short last pass repeats its last row, so the pass's own bytes are not `8 · len`.
        let read = r[PASS_ROWS - 1].as_ptr_range().end as usize - r[0].as_ptr() as usize;
        let hint = Ahead::new(r[0].as_ptr(), read, P::FORMAT.pass_step(), end);
        // SAFETY: as [`run`].
        unsafe { P::pass_hinted(PassArgs { rows: r, ysum, xs, hint }) }
    })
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
/// `fmt` and run `pass` over the rows [`PASS_ROWS`] at a time. A short last pass repeats
/// its last row in the unused slots (their results are dropped), so every pass is full
/// width and no tail kernel exists.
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
