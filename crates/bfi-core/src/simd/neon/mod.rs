//! NEON kernels (aarch64, where NEON is baseline). Two tables differ only in the byte
//! dot under the integer kernels: [`KERNELS_DOTPROD`] (`sdot`) when the CPU reports
//! `dotprod` at runtime ([`best`]), else [`KERNELS`] (`smull` + `sadalp`). With
//! `i8mm` as well, [`KERNELS_I8MM`] is the `dotprod` table with the q8 prefill groups on
//! `smmla` over the mm repack layout ([`i8mm_group`]).
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0` weights over `Q8_0` activations (tiles).
//! - [`kquant`]: `Q4_K`, `Q5_K`, `Q6_K` weights over `Q8_K` activations (tiles).
//! - [`group`]: the 8-row × T-token group kernels over `simd::repack`ed rows.
//! - [`attn`], [`expf`]: attention over several query rows; softmax and SwiGLU (a prefill's
//!   and a decode step's).
//! - [`mm_wide`]: the 16-row groups on `smmla` over token panels; [`quantize`]: the
//!   activation quantizer.
//! - [`idot`]: the two byte dots; [`i8mm`]: `smmla`; [`i8mm_group`]: the q8 prefill group
//!   on `smmla`.
//! - [`decode_rows`]: the one-token `Q1_0` and `Q8_0` passes, eight rows at a time
//!   (`simd::decode_rows`). `Q4_K`, `Q5_K` and `Q6_K` decode on their 1-row tiles.

use super::act::{BlockQ8K, BlockQ8_0};
use super::attn_rows;
use super::decode_rows::entry as rows_entry;
use super::decode_step::DECODE_STEPS;
use super::repack::GROUP_ROWS;
use super::prefill::{self, AttnPanels, AttnRows, Prefill};
use super::{Kernels, SimdLevel};

mod attn;
mod decode_rows;
mod expf;
mod float;
mod group;
mod i8mm;
mod i8mm_group;
mod idot;
mod kquant;
mod mm_wide;
#[cfg(test)]
pub(super) mod port_tests;
mod q8;
mod quantize;

use decode_rows::{Neon, Q1 as RowsQ1, Q8 as RowsQ8};
use idot::{Mull, Sdot};
use q8::{Pq2_0, Ptq1_0, Q1_0, Q8_0};

/// Whether the CPU has `dotprod` and `i8mm` ([`KERNELS_I8MM`]'s features).
fn has_i8mm() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod") && std::arch::is_aarch64_feature_detected!("i8mm")
}

/// The i8mm table when the CPU has `sdot` and `smmla`, else the dotprod table when it
/// has `sdot`, else the baseline one.
pub(super) fn best() -> &'static Kernels {
    if has_i8mm() {
        &KERNELS_I8MM
    } else if std::arch::is_aarch64_feature_detected!("dotprod") {
        &KERNELS_DOTPROD
    } else {
        &KERNELS
    }
}

/// Whether a test can run its `sdot` half here; without it the test counts as skipped.
#[cfg(test)]
fn dotprod_or_skip() -> bool {
    let found = std::arch::is_aarch64_feature_detected!("dotprod");
    if !found {
        crate::skip_test("dotprod not detected; the sdot half skipped");
    }
    found
}

/// The tables this CPU can run.
#[cfg(test)]
pub(super) fn detected() -> Vec<&'static Kernels> {
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    let tables = [(true, &KERNELS), (dotprod, &KERNELS_DOTPROD), (has_i8mm(), &KERNELS_I8MM)];
    tables.into_iter().filter(|t| t.0).map(|t| t.1).collect()
}

/// The level's `simd::prefill` table. The attention rows were timed on Neoverse N2, which
/// has `i8mm`; no CPU without it was, so there attention stays per pair.
pub(super) fn prefill() -> &'static Prefill {
    // SAFETY (every closure): NEON is baseline on aarch64.
    const ATTN: AttnRows = AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn::NeonRows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn::NeonRows>(outs, w, v, stride) },
        min_rows: 2,
    };
    const PANELS: AttnPanels = AttnPanels {
        pack: attn::pack,
        score: |panel, k, stride, scale, out| unsafe { attn::score(panel, k, stride, scale, out) },
        softmax: |scores| unsafe { expf::softmax_lanes(scores) },
        add: |outs, w, v, stride| unsafe { attn_rows::add_panel::<attn::NeonRows>(outs, w, v, stride) },
        step: attn::STEP,
        min_rows: 15,
    };
    static NEON: Prefill = Prefill {
        attn: Some(AttnRows { min_rows: usize::MAX, ..ATTN }),
        softmax: Some(|row| unsafe { expf::softmax(row) }),
        swiglu: Some(|gate, up| unsafe { expf::swiglu(gate, up) }),
        quantize: Some(quantize::quantize),
        ..prefill::NONE
    };
    static I8MM: Prefill = Prefill { attn: Some(ATTN), panels: Some(PANELS), wide: &mm_wide::WIDE, ..NEON };
    if has_i8mm() { &I8MM } else { &NEON }
}

/// Widest token tile of the K-quant tiles, the other tiles, and the group kernels.
/// Measured on the ARM runner (`.github/workflows/cpu-kernels.yml`, sdot table, pp512
/// medians in `docs/bench/cpu-kernels-phase3-2026-12-23.md`): 4 is the fastest group
/// and K tile width for every type (8 is 3-7% slower).
const K_TILE_TOKENS: usize = 4;
const TILE_TOKENS: usize = 8;
const GROUP_TOKENS: usize = 4;
/// Fewest prefill tokens for which repacking a group beats the 1-row tiles, per type in
/// table order (`Q8_0, Q1_0, PQ2_0, PTQ1_0, Q4_K, Q5_K, Q6_K`): the first batch where
/// group+repack measured faster than tile-only on the ARM CI runner (sdot table,
/// `BFI_GROUP_MIN_TOKENS`, 3072x1024, see docs/bench/cpu-kernels-phase3-2026-12-23.md).
/// The vmull table shares them; it was not measured separately.
const GROUP_MIN_TOKENS: [usize; 7] = [12, 48, 64, 64, 32, 24, 12];

/// The same for the i8mm table, whose tasks run 16-row `smmla` groups (`mm_wide`): the
/// smallest measured batch above 8 tokens (spec-decode verifies stay on the tiles) where
/// they beat the tiles on Neoverse N2, CPU kernels run 51745503243, group / tile time at
/// 8, 12, 16, 32 and 48 tokens: `Q8_0` .72 .56 .51 .44 .39, `Q1_0` .65 .50 .48 .40 .36,
/// `PQ2_0` 1.48 1.04 .91 .61 .60, `PTQ1_0` 3.63 2.29 1.96 1.10 .83, `Q4_K` .80 .63 .55 .45
/// .39, `Q5_K` .67 .54 .46 .37 .33, `Q6_K` .58 .47 .40 .33 .29.
const I8MM_GROUP_MIN_TOKENS: [usize; 7] = [12, 12, 16, 48, 12, 12, 12];

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[],
    tiles: quant_table!(
        tiles: [mull_q8_0, mull_q1_0, mull_pq2_0, mull_ptq1_0, mull_q4_k, mull_q5_k, mull_q6_k],
        groups: [mull_gq8, mull_gq8, mull_gq8, mull_gq8, mull_gk, mull_gk, mull_gk6],
        widths: (TILE_TOKENS, K_TILE_TOKENS, GROUP_TOKENS),
        min_tokens: GROUP_MIN_TOKENS
    ),
    // SAFETY: NEON is baseline on aarch64, so this baseline (`smull`) table needs no detection.
    decode_rows: &[
        unsafe { rows_entry::<Neon<RowsQ1, Mull>>() },
        unsafe { rows_entry::<Neon<RowsQ8, Mull>>() },
    ],
    decode_streams: &[],
    decode_steps: DECODE_STEPS,
};

pub(super) static KERNELS_DOTPROD: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[],
    tiles: quant_table!(
        tiles: [sdot_q8_0, sdot_q1_0, sdot_pq2_0, sdot_ptq1_0, sdot_q4_k, sdot_q5_k, sdot_q6_k],
        groups: [sdot_gq8, sdot_gq8, sdot_gq8, sdot_gq8, sdot_gk, sdot_gk, sdot_gk6],
        widths: (TILE_TOKENS, K_TILE_TOKENS, GROUP_TOKENS),
        min_tokens: GROUP_MIN_TOKENS
    ),
    // SAFETY: `best()` installs this table only after it detected `dotprod`.
    decode_rows: &[
        unsafe { rows_entry::<Neon<RowsQ1, Sdot>>() },
        unsafe { rows_entry::<Neon<RowsQ8, Sdot>>() },
    ],
    decode_streams: &[],
    decode_steps: DECODE_STEPS,
};

/// The `dotprod` table with the q8 prefill groups (`Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0`) on
/// `smmla`, two tokens per instruction, over the mm repack layout (`i8mm_group`),
/// bit-identical to the `sdot` kernels.
pub(super) static KERNELS_I8MM: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[],
    tiles: quant_table!(
        tiles: [sdot_q8_0, sdot_q1_0, sdot_pq2_0, sdot_ptq1_0, sdot_q4_k, sdot_q5_k, sdot_q6_k],
        groups: [i8mm_gq8, i8mm_gq8, i8mm_gq8, i8mm_gq8, sdot_gk, sdot_gk, sdot_gk6],
        widths: (TILE_TOKENS, K_TILE_TOKENS, GROUP_TOKENS),
        min_tokens: I8MM_GROUP_MIN_TOKENS,
        q8_repacks: [
            super::repack::repack_q8_0_mm,
            super::repack::repack_q1_0_mm,
            super::repack::repack_pq2_0_mm,
            super::repack::repack_ptq1_0_mm
        ]
    ),
    // SAFETY: `best()` installs this table only after it detected `dotprod` and `i8mm`.
    decode_rows: &[
        unsafe { rows_entry::<Neon<RowsQ1, Sdot>>() },
        unsafe { rows_entry::<Neon<RowsQ8, Sdot>>() },
    ],
    decode_streams: &[],
    decode_steps: DECODE_STEPS,
};

// Safe entry points. SAFETY: NEON is a mandatory part of the aarch64 baseline; the
// `dotprod` table is only installed after `best()` detected the extension.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { float::dot_f32_neon(a, b) }
}
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { float::axpy_neon(out, w, x) }
}

/// `unsafe fn $name<const T>`: a tile (`tile`) or group (`group`) entry over the generic
/// body `$body::<$g.., T>`; with a `$feature` the wrapper enables it, so the body (and
/// `sdot` in it) inlines with the extension on.
macro_rules! neon_entry {
    (tile $name:ident $(, $feature:literal)?: $body:ident<$($g:tt),*>, $blk:ty) => {
        /// SAFETY (caller): the CPU supports the table's byte dot.
        $(#[target_feature(enable = $feature)])?
        unsafe fn $name<const T: usize>(row: &[u8], xs: &[$blk], stride: usize, out: &mut [f32]) {
            // SAFETY: forwarded from the caller.
            unsafe { $body::<$($g,)* T>(row, xs, stride, out) }
        }
    };
    (group $name:ident $(, $feature:literal)?: $body:ident<$($g:tt),*>, $blk:ty) => {
        /// SAFETY (caller): the CPU supports the table's byte dot.
        $(#[target_feature(enable = $feature)])?
        unsafe fn $name<const T: usize>(packed: &[u8], xs: &[$blk], stride: usize, out: &mut [[f32; GROUP_ROWS]]) {
            // SAFETY: forwarded from the caller.
            unsafe { $body::<$($g,)* T>(packed, xs, stride, out) }
        }
    };
}

use group::{k_group, q8_group};
use i8mm_group::q8_group_mm;
use kquant::{q4_k_tile, q5_k_tile, q6_k_tile};
use q8::codes_tile;

neon_entry!(tile m_q8_0: codes_tile<Q8_0, Mull>, BlockQ8_0);
neon_entry!(tile m_q1_0: codes_tile<Q1_0, Mull>, BlockQ8_0);
neon_entry!(tile m_pq2_0: codes_tile<Pq2_0, Mull>, BlockQ8_0);
neon_entry!(tile m_ptq1_0: codes_tile<Ptq1_0, Mull>, BlockQ8_0);
neon_entry!(tile m_q4_k: q4_k_tile<Mull>, BlockQ8K);
neon_entry!(tile m_q5_k: q5_k_tile<Mull>, BlockQ8K);
neon_entry!(tile m_q6_k: q6_k_tile<Mull>, BlockQ8K);
neon_entry!(group m_gq8: q8_group<Mull>, BlockQ8_0);
neon_entry!(group m_gk: k_group<Mull, false>, BlockQ8K);
neon_entry!(group m_gk6: k_group<Mull, true>, BlockQ8K);
neon_entry!(tile s_q8_0, "dotprod": codes_tile<Q8_0, Sdot>, BlockQ8_0);
neon_entry!(tile s_q1_0, "dotprod": codes_tile<Q1_0, Sdot>, BlockQ8_0);
neon_entry!(tile s_pq2_0, "dotprod": codes_tile<Pq2_0, Sdot>, BlockQ8_0);
neon_entry!(tile s_ptq1_0, "dotprod": codes_tile<Ptq1_0, Sdot>, BlockQ8_0);
neon_entry!(tile s_q4_k, "dotprod": q4_k_tile<Sdot>, BlockQ8K);
neon_entry!(tile s_q5_k, "dotprod": q5_k_tile<Sdot>, BlockQ8K);
neon_entry!(tile s_q6_k, "dotprod": q6_k_tile<Sdot>, BlockQ8K);
neon_entry!(group s_gq8, "dotprod": q8_group<Sdot>, BlockQ8_0);
neon_entry!(group s_gk, "dotprod": k_group<Sdot, false>, BlockQ8K);
neon_entry!(group s_gk6, "dotprod": k_group<Sdot, true>, BlockQ8K);

width_dispatch!(tile mull_q8_0, BlockQ8_0, m_q8_0);
width_dispatch!(tile mull_q1_0, BlockQ8_0, m_q1_0);
width_dispatch!(tile mull_pq2_0, BlockQ8_0, m_pq2_0);
width_dispatch!(tile mull_ptq1_0, BlockQ8_0, m_ptq1_0);
width_dispatch!(tile mull_q4_k, BlockQ8K, m_q4_k);
width_dispatch!(tile mull_q5_k, BlockQ8K, m_q5_k);
width_dispatch!(tile mull_q6_k, BlockQ8K, m_q6_k);
width_dispatch!(group mull_gq8, BlockQ8_0, m_gq8);
width_dispatch!(group mull_gk, BlockQ8K, m_gk);
width_dispatch!(group mull_gk6, BlockQ8K, m_gk6);
width_dispatch!(tile sdot_q8_0, BlockQ8_0, s_q8_0);
width_dispatch!(tile sdot_q1_0, BlockQ8_0, s_q1_0);
width_dispatch!(tile sdot_pq2_0, BlockQ8_0, s_pq2_0);
width_dispatch!(tile sdot_ptq1_0, BlockQ8_0, s_ptq1_0);
width_dispatch!(tile sdot_q4_k, BlockQ8K, s_q4_k);
width_dispatch!(tile sdot_q5_k, BlockQ8K, s_q5_k);
width_dispatch!(tile sdot_q6_k, BlockQ8K, s_q6_k);
width_dispatch!(group sdot_gq8, BlockQ8_0, s_gq8);
width_dispatch!(group sdot_gk, BlockQ8K, s_gk);
width_dispatch!(group sdot_gk6, BlockQ8K, s_gk6);
width_dispatch!(group i8mm_gq8, BlockQ8_0, q8_group_mm);

/// The little-endian f16 at `b[off..off + 2]`, widened exactly by one base-ISA `fcvt`.
/// (`bfi_gguf::f16_to_f32` checks for `fp16` and calls out of line on every use: too much
/// for a tile that converts a scale per weight block.)
#[inline(always)]
fn f16_at(b: &[u8], off: usize) -> f32 {
    let h = &b[off..off + 2];
    let out: f32;
    // SAFETY: reads the 2 bytes of `h` (`ldr h` takes any alignment); half-to-single
    // `fcvt` is baseline aarch64.
    unsafe {
        core::arch::asm!(
            "ldr {t:h}, [{p}]",
            "fcvt {t:s}, {t:h}",
            p = in(reg) h.as_ptr(),
            t = lateout(vreg) out,
            // Not `preserves_flags`: a signalling NaN sets FPSR.IOC.
            options(pure, readonly, nostack),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::tests::assert_row_kernels_match_reference;
    use super::super::tile_tests::assert_tiles_match_reference;
    use super::*;

    #[test]
    fn regression_f16_at_widens_every_half_to_the_bits_of_the_reference() {
        for h in 0..=u16::MAX {
            let [lo, hi] = h.to_le_bytes();
            let (got, want) = (f16_at(&[0xFF, lo, hi], 1), bfi_gguf::f16_to_f32(h));
            assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{h:#06x}: {got} vs {want}");
        }
    }

    #[test]
    fn neon_kernels_match_their_scalar_references() {
        assert_row_kernels_match_reference(&KERNELS);
    }

    #[test]
    fn neon_tiles_match_the_dequantized_references_at_every_width() {
        assert_tiles_match_reference(&KERNELS);
        if dotprod_or_skip() {
            assert_tiles_match_reference(&KERNELS_DOTPROD);
        }
    }

    #[test]
    fn neon_q1_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
        use super::super::decode_rows_tests::assert_decode_rows_match_reference;
        assert_decode_rows_match_reference(&KERNELS);
        if dotprod_or_skip() {
            assert_decode_rows_match_reference(&KERNELS_DOTPROD);
        }
    }

    #[test]
    fn neon_q8_0_decode_rows_equal_the_scalar_reference_and_the_tile_bit_for_bit() {
        use super::super::decode_rows_tests::assert_q8_0_decode_rows_match_reference;
        assert_q8_0_decode_rows_match_reference(&KERNELS);
        if dotprod_or_skip() {
            assert_q8_0_decode_rows_match_reference(&KERNELS_DOTPROD);
        }
    }

    #[test]
    fn neon_k_quant_tiles_equal_the_exact_reference_bit_for_bit() {
        use super::super::k_tile_tests::assert_k_tiles_match_reference;
        assert_k_tiles_match_reference(&KERNELS);
        if dotprod_or_skip() {
            assert_k_tiles_match_reference(&KERNELS_DOTPROD);
        }
    }

    #[test]
    fn the_i8mm_table_passes_every_shared_check_where_detected() {
        use super::super::decode_rows_tests::{assert_decode_rows_match_reference, assert_q8_0_decode_rows_match_reference};
        if !has_i8mm() {
            crate::skip_test("i8mm not detected; i8mm table checks skipped");
            return;
        }
        // The tiles check runs every group against its tile (the smmla groups included).
        assert_row_kernels_match_reference(&KERNELS_I8MM);
        assert_tiles_match_reference(&KERNELS_I8MM);
        super::super::saturation_tests::assert_saturated_blocks_are_exact(&KERNELS_I8MM);
        assert_decode_rows_match_reference(&KERNELS_I8MM);
        assert_q8_0_decode_rows_match_reference(&KERNELS_I8MM);
        super::super::k_tile_tests::assert_k_tiles_match_reference(&KERNELS_I8MM);
    }

    #[test]
    fn neon_kernels_are_exact_on_saturated_blocks() {
        use super::super::saturation_tests::assert_saturated_blocks_are_exact;
        assert_saturated_blocks_are_exact(&KERNELS);
        if dotprod_or_skip() {
            assert_saturated_blocks_are_exact(&KERNELS_DOTPROD);
        }
    }
}
