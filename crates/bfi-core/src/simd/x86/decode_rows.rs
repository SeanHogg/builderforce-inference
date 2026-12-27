//! AVX2 passes of the decode kernel ([`crate::simd::decode_rows`]): eight rows · one
//! `Q8_0` activation row. [`Q8Loop`] is the one x86 loop (scales, activation loads, the
//! FMA of all eight rows in one vector), compiled under a feature set ([`Avx2Fma`]
//! here, the VNNI sets in `super::vnni`); each format supplies only its 8-row integer
//! dot of one 32-weight sub-block ([`RowsDot`]: [`Q1`], [`Q8`]), reduced by the shared
//! `hadd` tree ([`row_totals!`]).
//!
//! - `Q1_0` ([`Q1`]): transpose the activation bytes once for eight rows. A broadcast
//!   of each row's 32 bits, eight different right shifts and a byte mask give 0/1
//!   bytes in the same order. `maddubs` gives 16 pair sums of `S = Σ_set y`.
//!   The eight rows' pair sums reduce in one `hadd` tree to the rows' eight `S` (exact in
//!   i16: `|S| ≤ 32 · 128`), and `Σ w·y = 2S − Σy` in i32.
//! - `Q8_0` ([`Q8`]): the 1-row tile's own byte dot (`super::q8::pair_sums`: ggml's
//!   `|w| · sign(y, w)` through `maddubs` + `madd`), so every row's i32 is the tile's
//!   exactly; the eight rows' i32 lane sums reduce in one `hadd` tree and one
//!   128-bit-lane swap.
//!
//! Why the first AVX2 `Q1_0` pass gained only 1.25× (against 1.9× on NEON), from the
//! code (x64 is not measurable locally; the profile is the CI decode-profile job):
//! - the block's eight f16 scales were gathered as eight 2-byte stores into a stack
//!   array read back as one 16-byte load. A load spanning several smaller in-flight
//!   stores cannot be store-forwarded (Zen 3 and Intel alike), so every block paid a
//!   forwarding stall on the path into its four FMAs; with ~4 × 70 µops per block in
//!   flight the reorder window does not hide it. [`row_scales`] now packs the halves in
//!   two general registers and moves them over in one go (no memory round trip);
//! - the helpers (`set_pairs`, `row_totals`, `scales`) were `#[inline]` hints on
//!   `#[target_feature]` functions, `row_totals` taking its eight vectors as a
//!   by-value array. Not inlined, that array goes through the stack (8 stores + 8
//!   loads per sub-block) and the constants rematerialize per call. Every helper here
//!   is `#[inline(always)]` without its own target features (the NEON pass's pattern),
//!   so it always inlines into the loop's feature-enabled wrapper;
//! - the tree consumes the rows pairwise (`hadd(p0, p1)` as soon as both exist), so at
//!   most ~4 pair vectors are live: with the 4 constants, the activations, the scales
//!   and the accumulator the pass stays inside the 16 ymm registers at 8 rows (a 4-row
//!   pass would not save registers that matter, and would double the fixed per-pass
//!   reduction tail per row).

use core::arch::x86_64::*;
use core::marker::PhantomData;

use super::load32;
use super::q8::pair_sums;
use crate::simd::ahead::Hint;
use crate::simd::decode_rows::{self as dr, pass_features, Body, Format, On, PassArgs, PASS_ROWS};

/// The eight rows' i32 lane vectors (`$d!(r)` is row `r`'s) reduced to one vector, lane
/// `r` = row `r`'s total: per 128-bit lane an `hadd` tree of rows 0..4 and of rows 4..8,
/// consumed pairwise (`hadd(d0, d1)` as soon as both exist), then [`row_lanes`]. The
/// AVX2 and VNNI `Q8_0` / `Q1_0` passes share it. A macro, not a function: `$d!(r)` must
/// expand inside the feature-enabled body, one row at a time.
/// SAFETY (caller): inside an `unsafe` block with AVX2 on.
macro_rules! row_totals {
    ($d:ident) => {{
        use core::arch::x86_64::_mm256_hadd_epi32 as hadd;
        $crate::simd::x86::decode_rows::row_lanes(
            hadd(hadd($d!(0), $d!(1)), hadd($d!(2), $d!(3))),
            hadd(hadd($d!(4), $d!(5)), hadd($d!(6), $d!(7))),
        )
    }};
}
pub(super) use row_totals;

/// One format's x86 integer dot of one 32-weight sub-block, eight rows at once.
pub(super) trait RowsDot {
    const FORMAT: &'static Format;
    /// Lane `r`: the exact `Σ w·y` of row `r`'s sub-block whose codes start at byte `off`
    /// of the row, with the activations `y`, whose sum is `ysum` (0 unless
    /// `FORMAT.sums`).
    /// SAFETY (caller): the calling body has AVX2 and the implementation's own features
    /// on; `FORMAT.sub_bytes` readable bytes at `ptr[r] + off`.
    unsafe fn dots(ptr: &[*const u8; PASS_ROWS], off: usize, y: __m256i, ysum: i32) -> __m256i;
}

/// The AVX2 + FMA + F16C feature set (what `super::available` detects).
pub(super) struct Avx2Fma;

pass_features!(Avx2Fma => run_avx2, "avx2,fma,f16c");

/// The AVX2 pass of format `R`, as the table registers it (`decode_rows::entry`).
pub(super) type Avx2<R> = On<Avx2Fma, Q8Loop<R>>;

/// The eight rows' f16 scales at byte `off`, widened exactly (F16C): packed in two
/// general registers (`decode_rows::pack_scales`) and moved over in one go.
/// SAFETY (caller): F16C present; 2 readable bytes at every `ptr[r] + off`.
#[inline(always)]
unsafe fn row_scales(ptr: &[*const u8; PASS_ROWS], off: usize) -> __m256 {
    // SAFETY: the caller guarantees the scale bytes and F16C.
    unsafe {
        let (lo, hi) = dr::pack_scales(ptr, off);
        _mm256_cvtph_ps(_mm_set_epi64x(hi as i64, lo as i64))
    }
}

/// The x86 pass loop of format `R` over `Q8_0` activations, for every feature set.
pub(super) struct Q8Loop<R>(PhantomData<R>);

impl<R: RowsDot> Body for Q8Loop<R> {
    const FORMAT: &'static Format = R::FORMAT;
    /// SAFETY (caller): the calling body has AVX2 + FMA + F16C and `R`'s features on;
    /// each row is `xs.len() / subs` whole blocks of `R::FORMAT`; `ysum.len() ==
    /// xs.len()` when the format has sums.
    #[inline(always)]
    unsafe fn body<H: Hint>(PassArgs { rows, ysum, xs, hint }: PassArgs<'_, H>) -> [f32; PASS_ROWS] {
        let f = R::FORMAT;
        let nb = xs.len() / f.subs;
        debug_assert!(
            (!f.sums || ysum.len() == xs.len()) && rows.iter().all(|r| r.len() == nb * f.block_bytes)
        );
        let ptr: [*const u8; PASS_ROWS] = core::array::from_fn(|r| rows[r].as_ptr());
        // SAFETY: the caller's body has the features; block `b` (its scale at `f.scale`)
        // and sub-block `s`'s codes are inside every row, `i < xs.len()` (and `<
        // ysum.len()` with sums) by the caller's shape; `out` is 8 floats.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for b in 0..nb {
                hint.fetch(b * f.pass_step(), f.pass_step());
                let dw = row_scales(&ptr, b * f.block_bytes + f.scale);
                for s in 0..f.subs {
                    let i = f.subs * b + s;
                    let y = xs.get_unchecked(i);
                    let ys = if f.sums { *ysum.get_unchecked(i) } else { 0 };
                    let v = R::dots(&ptr, f.codes_at(b, s), load32(y.qs.as_ptr().cast()), ys);
                    let scale = _mm256_mul_ps(dw, _mm256_set1_ps(y.d));
                    acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(v), acc);
                }
            }
            let mut out = [0.0f32; PASS_ROWS];
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }
}

/// `Q1_0`: `Σ w·y = 2·Σ_set y − Σy`.
pub(super) struct Q1;

impl RowsDot for Q1 {
    const FORMAT: &'static Format = &dr::Q1_0;
    #[inline(always)]
    unsafe fn dots(ptr: &[*const u8; PASS_ROWS], off: usize, y: __m256i, ysum: i32) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and each row's 4 bit bytes at `off`.
        unsafe {
            // Group even dwords in the low half and odd ones in the high half,
            // then transpose the 4x4 bytes of each half. Dword k now contains
            // y[k], y[k+8], y[k+16], y[k+24]. All eight rows reuse this order.
            let even_odd = _mm256_permutevar8x32_epi32(y, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
            let transposed = _mm256_shuffle_epi8(
                even_odd,
                _mm256_setr_epi8(
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                ),
            );
            let shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let one = _mm256_set1_epi8(1);
            // Shifting dword k by k puts weight bit k+8*j at the low bit of
            // byte j. Only the order of exact i16 additions changes.
            macro_rules! p {
                ($r:expr) => {{
                    let bits = ptr[$r].add(off).cast::<i32>().read_unaligned();
                    let shifted = _mm256_srlv_epi32(_mm256_set1_epi32(bits), shifts);
                    _mm256_maddubs_epi16(_mm256_and_si256(shifted, one), transposed)
                }};
            }
            let h01 = _mm256_hadd_epi16(p!(0), p!(1));
            let h23 = _mm256_hadd_epi16(p!(2), p!(3));
            let h45 = _mm256_hadd_epi16(p!(4), p!(5));
            let h67 = _mm256_hadd_epi16(p!(6), p!(7));
            let h = _mm256_hadd_epi16(_mm256_hadd_epi16(h01, h23), _mm256_hadd_epi16(h45, h67));
            // Each 128-bit lane holds rows 0..8's half sums in order; add the halves.
            let halves = _mm_add_epi16(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
            let set = _mm256_cvtepi16_epi32(halves);
            _mm256_sub_epi32(_mm256_slli_epi32::<1>(set), _mm256_set1_epi32(ysum))
        }
    }
}

/// `Q8_0`: the codes dot the activations directly (no `Σy`).
pub(super) struct Q8;

impl RowsDot for Q8 {
    const FORMAT: &'static Format = &dr::Q8_0;
    #[inline(always)]
    unsafe fn dots(ptr: &[*const u8; PASS_ROWS], off: usize, y: __m256i, _ysum: i32) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and each row's 32 codes at `off`.
        unsafe {
            // Row r's 8 i32 lane sums, the tile's integer ops exactly (see the module doc).
            macro_rules! d {
                ($r:expr) => {{
                    let w = load32(ptr[$r].add(off));
                    pair_sums(_mm256_sign_epi8(w, w), _mm256_sign_epi8(y, w))
                }};
            }
            row_totals!(d)
        }
    }
}

/// Rows 0..4's (`h0`) and 4..8's (`h1`) per-128-bit-lane half sums, in row order (an
/// `hadd` tree of each four rows' i32 lane sums), added into one vector: lane `r` is
/// row `r`'s total.
/// SAFETY (caller): AVX2 present.
#[inline(always)]
pub(super) unsafe fn row_lanes(h0: __m256i, h1: __m256i) -> __m256i {
    // SAFETY: the caller guarantees AVX2.
    unsafe { _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(h0, h1), _mm256_permute2x128_si256::<0x31>(h0, h1)) }
}
