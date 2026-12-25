//! The one-token (decode) kernel: several packed weight rows · ONE quantized activation
//! row, [`PASS_ROWS`] rows per pass. The formats over `Q8_0` activations (`Q1_0`,
//! `Q8_0`) and over `Q8_K` activations (the K-quants `Q4_K`, `Q5_K`, `Q6_K`) run the same
//! driver.
//!
//! The 1-row tile at width 1 (`x86::q8` / `neon::q8`, `x86::kquant` / `neon::kquant`)
//! spends most of its instructions per block on things that are not the weights: a
//! horizontal sum of the integer dot(s), a scalar FMA (f32, or the K-quants' f64 fold)
//! that every next block waits on, and the per-token index math. A pass shares all of
//! that across [`PASS_ROWS`] rows:
//! - each activation block is loaded once and dotted with every row of the pass;
//! - the pass's per-row integer dots reduce together (one transposing tree, one vector
//!   per pass), and the float accumulators of all its rows live in vectors, so the FMA
//!   chain of each row runs beside the others instead of serially.
//!
//! This module is the format-independent part: the shape ([`Format`], registry data),
//! the activations a pass reads ([`DecodeActs`], picked by the pass's activation type,
//! [`DecodeAct`]), the driver every ISA's pass runs under ([`drive`]), and the
//! activation sums ([`act_sums`]) a format may ask for. Each format supplies only its
//! per-ISA 8-row pass loop (a [`Body`]: `x86::decode_rows{,_k}`, `neon::decode_rows{,_k}`),
//! which a table registers compiled under one target-feature set ([`Features`], declared
//! once per set by [`pass_features!`]) as the [`Pass`] [`On`]`<F, B>`, in its
//! `decode_rows` as a [`DecodeRows`]. `Q1_0` asks for the sums
//! (`Σ w·y = 2·Σ_set y − Σy`); a format that does not never has them computed or read.
//!
//! Numerics: a `Q8_0`-activation row runs `acc = fma(d_w · d_y, Σ w·y, acc)` per
//! 32-weight sub-block in order, with the exact integer `Σ w·y`; a K-quant row runs the
//! tile's f64 fold (`tile::k_fold`, `k_fold_merged` without mins) per super-block in
//! order, with the tile's exact integers `S` and `M`. Either way the same IEEE operations,
//! lane by lane, as the 1-row tile, so a decode row equals the prefill tile (and group)
//! bit for bit.

use core::marker::PhantomData;

use super::act::{ActBlock, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::ahead::Ahead;

/// Rows of one pass (one f32 vector lane per row on AVX2, two vectors on NEON).
pub(crate) const PASS_ROWS: usize = 8;

/// The shape of one weight format's block, as the decode driver and passes read it:
/// an f16 scale `d` at byte [`Format::scale`] (and, for a format with mins, an f16
/// `dmin` at [`Format::min`]), and [`Format::subs`] groups of codes, one activation
/// block of [`Format::act_elems`] weights per group.
pub(crate) struct Format {
    pub type_id: u32,
    /// The name panics and test cases print.
    pub name: &'static str,
    pub block_bytes: usize,
    /// Activation blocks per weight block: 32-weight `Q8_0` sub-blocks, or the one
    /// 256-weight `Q8_K` super-block of a K-quant.
    pub subs: usize,
    /// Weights per activation block (the pass's activation type's `ELEMS`).
    pub act_elems: usize,
    /// Byte offset of the block's f16 scale `d`.
    pub scale: usize,
    /// Byte offset of the block's f16 `dmin` (the fold's `m = −dmin`), for a format
    /// with separate mins; `None` folds `S + M` as one integer (`tile::k_fold_merged`).
    pub min: Option<usize>,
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

    /// Bytes one block step of a pass reads: one block of every row.
    #[inline(always)]
    pub(crate) const fn pass_step(&self) -> usize {
        PASS_ROWS * self.block_bytes
    }
}

/// `Q1_0`: 128 sign bits (4 bytes per 32 weights); its passes need `Σy`.
pub(crate) const Q1_0: Format = Format {
    type_id: bfi_gguf::TYPE_Q1_0,
    name: "q1_0",
    block_bytes: bfi_gguf::BLOCK_Q1_0_BYTES,
    subs: bfi_gguf::QK1_0 / QK8_0,
    act_elems: QK8_0,
    scale: 0,
    min: None,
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
    act_elems: QK8_0,
    scale: 0,
    min: None,
    codes: 2,
    sub_bytes: QK8_0,
    sums: false,
};

/// `Q4_K`: `d`, `dmin`, 12 bytes of packed 6-bit scales and mins, then 128 bytes of
/// 4-bit codes (the block's one "sub-block": one `Q8_K` activation block). The mins'
/// `Σy` come with the activations (`bsums`), so no [`act_sums`].
pub(crate) const Q4_K: Format = Format {
    type_id: bfi_gguf::TYPE_Q4_K,
    name: "q4_k",
    block_bytes: bfi_gguf::BLOCK_Q4_K_BYTES,
    subs: 1,
    act_elems: QK_K,
    scale: 0,
    min: Some(2),
    codes: 16,
    sub_bytes: QK_K / 2,
    sums: false,
};

/// `Q5_K`: `Q4_K`'s `d`, `dmin` and 12 bytes of packed scales and mins, then the codes:
/// 32 bytes of fifth bits (`qh`) and 128 bytes of low 4 bits (`qs`), from byte 16.
pub(crate) const Q5_K: Format = Format {
    type_id: bfi_gguf::TYPE_Q5_K,
    name: "q5_k",
    block_bytes: bfi_gguf::BLOCK_Q5_K_BYTES,
    subs: 1,
    act_elems: QK_K,
    scale: 0,
    min: Some(2),
    codes: 16,
    sub_bytes: QK_K / 8 + QK_K / 2,
    sums: false,
};

/// `Q6_K`: 128 bytes of low 4 bits and 64 of high 2 bits (the codes, from byte 0), the
/// 16 signed sub-block scales, then `d`. Its `−32` offset shares `d`, so no `dmin`.
pub(crate) const Q6_K: Format = Format {
    type_id: bfi_gguf::TYPE_Q6_K,
    name: "q6_k",
    block_bytes: bfi_gguf::BLOCK_Q6_K_BYTES,
    subs: 1,
    act_elems: QK_K,
    scale: QK_K / 2 + QK_K / 4 + QK_K / 16,
    min: None,
    codes: 0,
    sub_bytes: QK_K / 2 + QK_K / 4,
    sums: false,
};

/// The one activation row of a decode, in every format a call's passes may read. A
/// pass reads the slice of its own activation type ([`DecodeAct::of`]).
#[derive(Clone, Copy)]
pub(crate) struct DecodeActs<'a> {
    pub q8_0: &'a [BlockQ8_0],
    /// [`act_sums`] of `q8_0` when a [`Format::sums`] entry reads them, else empty.
    pub q8_0_sums: &'a [i32],
    pub q8k: &'a [BlockQ8K],
}

/// An activation block type a pass reads, and where [`DecodeActs`] holds it.
pub(crate) trait DecodeAct: ActBlock {
    fn of<'a>(acts: &DecodeActs<'a>) -> &'a [Self];
}

impl DecodeAct for BlockQ8_0 {
    fn of<'a>(acts: &DecodeActs<'a>) -> &'a [Self] {
        acts.q8_0
    }
}

impl DecodeAct for BlockQ8K {
    fn of<'a>(acts: &DecodeActs<'a>) -> &'a [Self] {
        acts.q8k
    }
}

/// `out.len()` packed rows (`rows`, equal lengths of whole blocks, back to back) · the
/// one quantized activation row in `acts` of the entry's activation type (at least the
/// rows' block count · `subs` blocks). `acts.q8_0_sums` is [`act_sums`] of `acts.q8_0`
/// when the entry's [`Format::sums`] is set, else ignored (it may be empty).
pub(crate) type RowsFn = fn(rows: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]);

/// One `decode_rows` registry entry: a format and the table's kernel for it.
pub(crate) struct DecodeRows {
    pub format: &'static Format,
    pub rows: RowsFn,
}

/// One ISA's pass of one format, as a table registers it ([`entry`]).
pub(crate) trait Pass {
    const FORMAT: &'static Format;
    /// The activation block the pass reads (`FORMAT.act_elems` weights each).
    type Act: DecodeAct;
    /// Rows `rows[r]` (each `xs.len() / subs` whole blocks of [`Pass::FORMAT`]) · `xs`,
    /// whose per-block activation sums are `ysum` (`xs.len()` of them for a
    /// [`Format::sums`] format, else empty), prefetching along `ahead` ([`ahead_of`]).
    /// Returns each row's dot.
    /// SAFETY (caller): the CPU has the features the implementing table requires.
    unsafe fn pass_ahead(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[Self::Act], ahead: Ahead) -> [f32; PASS_ROWS];

    /// [`Pass::pass_ahead`] with nothing after this pass's rows.
    /// SAFETY (caller): as [`Pass::pass_ahead`].
    #[cfg(all(test, target_arch = "x86_64"))]
    unsafe fn pass(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[Self::Act]) -> [f32; PASS_ROWS] {
        let ahead = ahead_of(Self::FORMAT, rows, rows[PASS_ROWS - 1].as_ptr_range().end);
        // SAFETY: forwarded from the caller.
        unsafe { Self::pass_ahead(rows, ysum, xs, ahead) }
    }
}

/// One ISA's pass loop of one format, with no target features of its own: an
/// `#[inline(always)]` body that compiles inside the [`Features`] wrapper it runs under,
/// so its intrinsics (and its helpers') take that wrapper's features.
pub(crate) trait Body {
    const FORMAT: &'static Format;
    /// The activation block the loop reads (`FORMAT.act_elems` weights each).
    type Act: DecodeAct;
    /// [`Pass::pass_ahead`]'s computation over its operands.
    /// SAFETY (caller): the calling function has the features the loop's instructions
    /// need, plus [`Pass::pass_ahead`]'s shape.
    unsafe fn body(args: PassArgs<'_, Self::Act>) -> [f32; PASS_ROWS];
}

/// One pass's operands ([`Pass::pass_ahead`]'s), as a [`Features`] set hands them to the loop.
pub(crate) struct PassArgs<'a, A> {
    pub rows: &'a [&'a [u8]; PASS_ROWS],
    pub ysum: &'a [i32],
    pub xs: &'a [A],
    /// What the pass prefetches: one [`Format::pass_step`] per block.
    pub ahead: Ahead,
}

/// A target-feature set a [`Body`] is compiled under (declared by [`pass_features!`]).
pub(crate) trait Features {
    /// `B::body` inside a function with this set's features enabled.
    /// SAFETY (caller): the CPU has the features, plus [`Pass::pass_ahead`]'s shape.
    unsafe fn run<B: Body>(args: PassArgs<'_, B::Act>) -> [f32; PASS_ROWS];
}

/// The pass of loop `B` compiled under feature set `F`: every table's [`Pass`].
pub(crate) struct On<F, B>(PhantomData<(F, B)>);

impl<F: Features, B: Body> Pass for On<F, B> {
    const FORMAT: &'static Format = B::FORMAT;
    type Act = B::Act;
    /// SAFETY (caller): the CPU has `F`'s features (the table holding the entry is
    /// installed only after they were detected), plus [`Pass::pass_ahead`]'s shape.
    unsafe fn pass_ahead(rows: &[&[u8]; PASS_ROWS], ysum: &[i32], xs: &[B::Act], ahead: Ahead) -> [f32; PASS_ROWS] {
        // SAFETY: forwarded from the caller.
        unsafe { F::run::<B>(PassArgs { rows, ysum, xs, ahead }) }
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
        unsafe fn $run<B: $crate::simd::decode_rows::Body>(
            a: $crate::simd::decode_rows::PassArgs<'_, B::Act>,
        ) -> [f32; $crate::simd::decode_rows::PASS_ROWS] {
            // SAFETY: forwarded from the caller.
            unsafe { B::body(a) }
        }

        impl $crate::simd::decode_rows::Features for $set {
            #[inline(always)]
            unsafe fn run<B: $crate::simd::decode_rows::Body>(
                args: $crate::simd::decode_rows::PassArgs<'_, B::Act>,
            ) -> [f32; $crate::simd::decode_rows::PASS_ROWS] {
                // SAFETY: forwarded from the caller.
                unsafe { $run::<B>(args) }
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
/// The entry calls [`Pass::pass_ahead`] with no further check: install it only in a table
/// that is selected after the CPU features `P` requires were detected.
pub(crate) const unsafe fn entry<P: Pass>() -> DecodeRows {
    assert!(P::FORMAT.act_elems == <P::Act as ActBlock>::ELEMS, "a pass reads its format's activation blocks");
    DecodeRows { format: P::FORMAT, rows: run::<P> }
}

fn run<P: Pass>(rows: &[u8], acts: &DecodeActs<'_>, out: &mut [f32]) {
    let end = rows.as_ptr_range().end;
    drive(P::FORMAT, rows, P::Act::of(acts), acts.q8_0_sums, out, &|r, ysum, xs| {
        // SAFETY: an entry sits only in a table that is installed after its features were
        // detected; `drive` hands the pass the shape [`Pass::pass_ahead`] takes.
        unsafe { P::pass_ahead(r, ysum, xs, ahead_of(P::FORMAT, r, end)) }
    })
}

/// The prefetch run of the pass over `rows` (back to back from `rows[0]`), of a call
/// whose rows end at `end`.
#[inline(always)]
fn ahead_of(fmt: &Format, rows: &[&[u8]; PASS_ROWS], end: *const u8) -> Ahead {
    Ahead::new(rows[0].as_ptr(), PASS_ROWS * rows[0].len(), fmt.pass_step(), end)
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
pub(crate) type PassFn<'a, B> = &'a dyn Fn(&[&[u8]; PASS_ROWS], &[i32], &[B]) -> [f32; PASS_ROWS];

/// The shared driver of every format's and ISA's [`RowsFn`], whatever its activation
/// block `B`: check the shape against `fmt` and run `pass` over the rows [`PASS_ROWS`]
/// at a time. A short last pass repeats its last row in the unused slots (their results
/// are dropped), so every pass is full width and no tail kernel exists.
pub(crate) fn drive<B>(fmt: &Format, rows: &[u8], xs: &[B], ysum: &[i32], out: &mut [f32], pass: PassFn<'_, B>) {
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
