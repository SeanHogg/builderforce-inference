//! AVX2 + FMA (+ F16C) kernels (x86_64). [`KERNELS`] is installed only after
//! [`available`] confirmed all three features at runtime; every entry point relies on it.
//! [`best`] picks, on top of that, a table whose decode passes and prefill group kernels
//! run on VNNI ([`KERNELS_AVX512_VNNI`], [`KERNELS_AVX_VNNI`]); the three tables share
//! the AVX2 1-row tiles and the widths ([`x86_tiles!`]).
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0` tiles; [`kquant`]: `Q4_K`, `Q5_K`, `Q6_K` tiles.
//! - [`group`]: the 8-row × T-token group kernels over `simd::repack`ed rows.
//! - [`decode_rows`]: the one-token `Q1_0` and `Q8_0` passes, eight rows at a time
//!   (`simd::decode_rows`). `Q4_K`, `Q5_K` and `Q6_K` decode on their 1-row tiles.
//! - [`k_row`], [`q8_seq`]: the AVX-512 VNNI table's other one-row decode kernels
//!   (`decode_streams`), which `cpu::decode_pick` times against those.
//! - [`vnni`]: the decode passes' VNNI integer dots; [`vnni_group`]: the VNNI prefill group
//!   kernels.
//! - [`PREFILL_AVX512`] (`simd::prefill`, AVX-512 VNNI CPUs): [`attn512`] attention over
//!   several query rows, [`panel512`] over panels of 16, [`exp512`] softmax / SwiGLU / activation
//!   quantizer, [`vnni_wide`] 16-row groups, [`amx_wide`] the same on AMX int8 tiles ([`amx`]) for
//!   long calls.
//! - [`PREFILL_AVX2`] (every other CPU): [`attn256`] and [`exp256`], the same attention, softmax,
//!   SwiGLU and quantizer on 8 lanes; no panels.
//! - [`layout512`], [`layout_avx2`]: one-token kernels over interleaved weights.
//!   [`layout_avx2_pack`] writes those weights and packs them for [`group`] on AVX2.
//!   [`grouped`] chooses which types a CPU stores that way.
//!
//! Block scales convert with F16C (f16 → f32 is exact: the scalar conversion's value).

use core::arch::x86_64::*;

use super::act::{BlockQ8K, BlockQ8_0};
use super::attn_rows;
use super::decode_rows::entry as rows_entry;
use super::decode_step::{DecodeStep, DECODE_STEPS, DECODE_STEPS_STREAM};
use super::layout::LayoutKernel;
use super::prefill::{AttnPanels, AttnRows, Prefill, NONE};
use super::wide::Expand;
use super::{Kernels, QuantDot, SimdLevel};
use bfi_gguf::{TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

mod amx;
mod amx_wide;
mod attn256;
mod attn512;
mod decode_rows;
mod exp256;
mod exp512;
mod expand512;
mod float;
mod group;
mod k_row;
mod kquant;
pub(super) mod grouped;
mod layout512;
mod layout512_write;
mod layout_avx2;
mod layout_avx2_pack;
mod panel512;
mod q8;
mod q8_seq;
mod repack512;
mod vnni;
mod vnni_group;
mod vnni_wide;

use decode_rows::{Avx2, Q1 as RowsQ1, Q8 as RowsQ8};
use group::{k_group, q8_group};
use kquant::{q4_k_tile, q5_k_tile, q6_k_tile};
use q8::{codes_tile, Pq2_0, Ptq1_0, Q1_0, Q8_0};
use vnni::{Avx512Vnni, AvxVnni, Evex, Q1Mask, Q8Vnni, Vex};
use vnni_group::{k_group_avx512_vnni, k_group_avx_vnni, q8_group_avx512_vnni, q8_group_avx_vnni};

/// AVX2, FMA and F16C all present on this CPU.
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// The fastest table this CPU runs: AVX-512 VNNI, else AVX-VNNI, else AVX2. Called only
/// after [`available`] held (each VNNI check includes it anyway).
pub(super) fn best() -> &'static Kernels {
    if vnni::avx512_vnni() {
        &KERNELS_AVX512_VNNI
    } else if vnni::avx_vnni() {
        &KERNELS_AVX_VNNI
    } else {
        &KERNELS
    }
}

/// The tables this CPU can run.
#[cfg(test)]
pub(super) fn detected() -> Vec<&'static Kernels> {
    let tables = [(available(), &KERNELS), (vnni::avx_vnni(), &KERNELS_AVX_VNNI), (vnni::avx512_vnni(), &KERNELS_AVX512_VNNI)];
    tables.into_iter().filter(|t| t.0).map(|t| t.1).collect()
}

/// Called only after [`available`] held. AVX-512 VNNI uses AMX for long calls when
/// available. The AVX2 fallback packs interleaved `Q4_K` and `Q6_K` groups into halves.
pub(super) fn prefill() -> &'static Prefill {
    if amx::amx_int8() {
        &PREFILL_AMX
    } else if vnni::avx512_vnni() {
        &PREFILL_AVX512
    } else {
        &PREFILL_AVX2
    }
}

/// Every 16-row group table this CPU can run; a test without the AMX one says so.
#[cfg(test)]
pub(super) fn wide_tables() -> Vec<&'static [super::wide::WideGroup]> {
    if !amx::amx_int8() {
        crate::skip_test("AMX int8 not available; only the AVX-512 groups ran");
    }
    let tables: [(bool, &'static [super::wide::WideGroup]); 2] = [(vnni::avx512_vnni(), &vnni_wide::WIDE), (amx::amx_int8(), &amx_wide::WIDE)];
    tables.into_iter().filter(|t| t.0).map(|t| t.1).collect()
}

/// The interleaved layouts this CPU has kernels for (`simd::layout`). Called only after
/// [`available`] held.
pub(super) fn layouts() -> &'static [LayoutKernel] {
    if vnni::avx512_vnni() { &layout512::LAYOUTS } else { &layout_avx2::LAYOUTS }
}

/// Fewest prefill tokens for which [`PREFILL_AVX2`] packs tiles from stored groups. An
/// assumed threshold: no batch size was timed to choose it.
const AVX2_HALVES_MIN_TOKENS: usize = 8;

// SAFETY (every closure): `prefill()` is called only after `available()` detected AVX2 + FMA +
// F16C.
static PREFILL_AVX2: Prefill = Prefill {
    attn: Some(AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn256::Avx2Rows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn256::Avx2Rows>(outs, w, v, stride) },
        min_rows: 2,
    }),
    softmax: Some(|row| unsafe { exp256::softmax(row) }),
    swiglu: Some(|gate, up| unsafe { exp256::swiglu(gate, up) }),
    quantize: Some(|x, qs| unsafe { exp256::quantize(x, qs) }),
    halves: &[
        (TYPE_Q4_K, Expand { expand: |g, o| unsafe { layout_avx2_pack::expand_q4_k(g, o) }, min_tokens: AVX2_HALVES_MIN_TOKENS }),
        (TYPE_Q6_K, Expand { expand: |g, o| unsafe { layout_avx2_pack::expand_q6_k(g, o) }, min_tokens: AVX2_HALVES_MIN_TOKENS }),
    ],
    ..NONE
};

// SAFETY (every closure): `prefill()` returns this table only after `vnni::avx512_vnni()`
// detected AVX-512 F/BW/VL/VNNI on top of AVX2 + FMA + F16C.
static PREFILL_AVX512: Prefill = Prefill {
    attn: Some(AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn512::Avx512Rows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn512::Avx512Rows>(outs, w, v, stride) },
        min_rows: 2,
    }),
    panels: Some(AttnPanels {
        pack: |q, panel| unsafe { panel512::pack(q, panel) },
        score: |panel, k, stride, scale, out| unsafe { panel512::score(panel, k, stride, scale, out) },
        softmax: |scores| unsafe { exp512::softmax_lanes(scores) },
        add: |outs, w, v, stride| unsafe { panel512::add(outs, w, v, stride) },
        step: float::DOT_STEP,
        // ns per (query, key), `attn` and its softmax -> panels, at 128 / 512 / 2048 keys on a
        // Xeon 6973P-C (CPU kernels run 51908211552, one thread, one round): 8 rows 7.6 / 8.0 /
        // 14.7 -> 9.3 / 9.6 / 15.1, 10 rows 7.7 / 8.8 / 14.3 -> 7.7 / 8.0 / 12.4, 12 rows 7.8 /
        // 8.9 / 13.5 -> 6.5 / 6.7 / 10.4. On an EPYC 9V45 and a Xeon 6975P-C (run 51873849720)
        // 8 rows were slower or level and 16 faster.
        min_rows: 12,
    }),
    softmax: Some(|row| unsafe { exp512::softmax(row) }),
    swiglu: Some(|gate, up| unsafe { exp512::swiglu(gate, up) }),
    quantize: Some(|x, qs| unsafe { exp512::quantize(x, qs) }),
    groups: "avx512-vnni",
    wide: &vnni_wide::WIDE,
    halves: &[],
    wide_short: None,
};

/// Fewest tokens of a call for the AMX groups: a tile is 16 tokens, and their packing costs
/// more. On a Xeon 6973P-C (run 51896254393) they were slower than the AVX-512 ones at 4
/// (`Q8_0`) and 8 tokens (`Q4_K_M`), level with them at 32 and faster at 128 (`Q4_K_M`).
/// Run 51973422870 kept this threshold fixed and checked calls on both sides of it.
const AMX_MIN_TOKENS: usize = 128;

// SAFETY: as `PREFILL_AVX512`, and `amx::amx_int8()` held.
static PREFILL_AMX: Prefill = Prefill { groups: "amx-int8", wide: &amx_wide::WIDE, wide_short: Some((AMX_MIN_TOKENS, &vnni_wide::WIDE)), ..PREFILL_AVX512 };

/// Widest token tile of the 1-row tiles and of the group kernels (measured: see
/// `docs/bench/cpu-kernels-phase3-2026-12-23.md`).
const TILE_TOKENS: usize = 8;
const GROUP_TOKENS: usize = 4;
/// Fewest prefill tokens for which repacking a group beats the 1-row tiles, per type in
/// table order (`Q8_0, Q1_0, PQ2_0, PTQ1_0, Q4_K, Q5_K, Q6_K`): the first batch where
/// group+repack measured faster than tile-only (`BFI_GROUP_MIN_TOKENS`, 3072x1024, see
/// docs/bench/cpu-kernels-phase3-2026-12-23.md).
const GROUP_MIN_TOKENS: [usize; 7] = [16, 32, 24, 32, 64, 32, 24];

/// The same for the AVX-512 VNNI table, whose tasks run 16-row groups (`vnni_wide`): the
/// smallest measured batch above 8 tokens (spec-decode verifies stay on the tiles) where
/// they beat the tiles on an EPYC 9V45, CPU kernels run 51751211509, group / tile time at
/// 8, 12, 16, 24 and 32 tokens: `Q8_0` .19 .16 .14 .14 .13, `Q1_0` .15 .13 .12 .12 .11,
/// `PQ2_0` 2.52 1.65 1.28 .90 .70, `PTQ1_0` 2.97 1.86 1.52 1.04 .80, `Q4_K` .48 .39 .36 .37
/// .33, `Q5_K` .48 .40 .36 .34 .30, `Q6_K` .44 .35 .33 .32 .29.
const AVX512_GROUP_MIN_TOKENS: [usize; 7] = [12, 12, 24, 32, 12, 12, 12];

/// An x86 tile table: the AVX2 1-row tiles and widths every x86 table shares, with the
/// table's own group kernels and thresholds (in table order).
macro_rules! x86_tiles {
    ($min_tokens:ident: $($group:ident),* $(,)?) => {
        quant_table!(
            tiles: [tile_q8_0, tile_q1_0, tile_pq2_0, tile_ptq1_0, tile_q4_k, tile_q5_k, tile_q6_k],
            groups: [$($group),*],
            widths: (TILE_TOKENS, TILE_TOKENS, GROUP_TOKENS),
            min_tokens: $min_tokens
        )
    };
}

/// The AVX2 tiles and group kernels (AVX2 + FMA + F16C only).
const TILES: &[QuantDot] =
    x86_tiles!(GROUP_MIN_TOKENS: group_q8, group_q8_small, group_q8_small, group_q8_small, group_k_sum4, group_k_sum4, group_k);

/// What the three tables start from; each sets its own `decode_rows`, a VNNI table its own
/// group kernels, and the AVX-512 VNNI one its `decode_streams` and `decode_steps`.
const BASE: Kernels = Kernels {
    level: SimdLevel::Avx2Fma,
    dot_f32,
    axpy,
    rows: &[],
    tiles: TILES,
    decode_rows: &[],
    decode_streams: &[],
    decode_steps: DECODE_STEPS,
};

pub(super) static KERNELS: Kernels = Kernels {
    // SAFETY: this table is installed only after `available()` detected AVX2 + FMA + F16C.
    decode_rows: &[
        unsafe { rows_entry::<Avx2<RowsQ1>>() },
        unsafe { rows_entry::<Avx2<RowsQ8>>() },
    ],
    ..BASE
};

/// AVX-VNNI decode passes: `Q8_0` on VEX `vpdpbusd` (`Q1_0` keeps the AVX2 pass: its bit
/// expansion costs the same either way); the `Q8_0` and K-quant prefill groups on VEX
/// `vpdpbusd` (`super::vnni_group`), group width 4 as on AVX2.
pub(super) static KERNELS_AVX_VNNI: Kernels = Kernels {
    // The VNNI group kernels (the `SMALL` AVX2 q8 group keeps Q1_0 / PQ2_0 / PTQ1_0).
    // SAFETY (the VNNI groups): installed only after `vnni::avx_vnni()`.
    tiles: x86_tiles!(
        GROUP_MIN_TOKENS:
        group_q8_avx_vnni,
        group_q8_small,
        group_q8_small,
        group_q8_small,
        group_k_pair_avx_vnni,
        group_k_pair_avx_vnni,
        group_k_avx_vnni
    ),
    decode_rows: &[
        // SAFETY: this table is installed only after `available()` detected AVX2 + FMA + F16C.
        unsafe { rows_entry::<Avx2<RowsQ1>>() },
        // SAFETY: installed only after `vnni::avx_vnni()` detected AVX-VNNI on
        // top of AVX2 + FMA + F16C.
        unsafe { rows_entry::<AvxVnni<Q8Vnni<Vex>>>() },
    ],
    ..BASE
};

/// AVX-512 VNNI decode passes: `Q1_0` on byte k-masks, `Q8_0` on EVEX `vpdpbusd` (ymm),
/// with the one-row streams ([`q8_seq`], [`k_row`]) as other decode steps; the
/// `Q8_0` prefill group on zmm, the K-quant groups on EVEX ymm.
pub(super) static KERNELS_AVX512_VNNI: Kernels = Kernels {
    // SAFETY (the VNNI groups): installed only after `vnni::avx512_vnni()`.
    tiles: x86_tiles!(
        AVX512_GROUP_MIN_TOKENS:
        group_q8_avx512_vnni,
        group_q8_small,
        group_q8_small,
        group_q8_small,
        group_k_pair_avx512_vnni,
        group_k_pair_avx512_vnni,
        group_k_avx512_vnni
    ),
    // SAFETY (all): installed only after `vnni::avx512_vnni()` detected AVX-512
    // F/BW/VL/VNNI on top of AVX2 + FMA + F16C.
    decode_rows: &[
        unsafe { rows_entry::<Avx512Vnni<Q1Mask>>() },
        unsafe { rows_entry::<Avx512Vnni<Q8Vnni<Evex>>>() },
    ],
    // SAFETY: as above.
    decode_streams: &[
        (TYPE_Q8_0, DecodeStep::StreamAhead, unsafe { q8_seq::entry() }),
        (TYPE_Q4_K, DecodeStep::Stream, unsafe { k_row::entry::<k_row::Q4>() }),
        (TYPE_Q4_K, DecodeStep::StreamAhead, unsafe { k_row::entry_ahead::<k_row::Q4>() }),
        (TYPE_Q5_K, DecodeStep::Stream, unsafe { k_row::entry::<k_row::Q5>() }),
        (TYPE_Q5_K, DecodeStep::StreamAhead, unsafe { k_row::entry_ahead::<k_row::Q5>() }),
        (TYPE_Q6_K, DecodeStep::Stream, unsafe { k_row::entry::<k_row::Q6>() }),
        (TYPE_Q6_K, DecodeStep::StreamAhead, unsafe { k_row::entry_ahead::<k_row::Q6>() }),
    ],
    decode_steps: DECODE_STEPS_STREAM,
    ..BASE
};

// Safe entry points for the table. SAFETY (all): the table is only installed, and the
// tests only call these, after `available()` returned true.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { float::dot_f32_avx2(a, b) }
}
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    // SAFETY: see above — AVX2 + FMA + F16C are present.
    unsafe { float::axpy_avx2(out, w, x) }
}
width_dispatch!(tile tile_q8_0, BlockQ8_0, codes_tile, Q8_0);
width_dispatch!(tile tile_q1_0, BlockQ8_0, codes_tile, Q1_0);
width_dispatch!(tile tile_pq2_0, BlockQ8_0, codes_tile, Pq2_0);
width_dispatch!(tile tile_ptq1_0, BlockQ8_0, codes_tile, Ptq1_0);
width_dispatch!(tile tile_q4_k, BlockQ8K, q4_k_tile);
width_dispatch!(tile tile_q5_k, BlockQ8K, q5_k_tile);
width_dispatch!(tile tile_q6_k, BlockQ8K, q6_k_tile);
width_dispatch!(group group_q8, BlockQ8_0, q8_group, false);
width_dispatch!(group group_q8_small, BlockQ8_0, q8_group, true);
width_dispatch!(group group_k, BlockQ8K, k_group, false, true);
width_dispatch!(group group_k_sum4, BlockQ8K, k_group, true, false);
width_dispatch!(group group_q8_avx_vnni, BlockQ8_0, q8_group_avx_vnni);
width_dispatch!(group group_q8_avx512_vnni, BlockQ8_0, q8_group_avx512_vnni);
width_dispatch!(group group_k_pair_avx_vnni, BlockQ8K, k_group_avx_vnni, true, false);
width_dispatch!(group group_k_pair_avx512_vnni, BlockQ8K, k_group_avx512_vnni, true, false);
width_dispatch!(group group_k_avx_vnni, BlockQ8K, k_group_avx_vnni, false, true);
width_dispatch!(group group_k_avx512_vnni, BlockQ8K, k_group_avx512_vnni, false, true);

/// 32 bytes at `p`. SAFETY (caller): `p..p+32` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load32(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 32 readable bytes at `p`.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// The little-endian f16 at `b[off..off + 2]`, widened exactly.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn f16_at(b: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([b[off], b[off + 1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(test)]
#[path = "table_tests.rs"]
mod tests;
