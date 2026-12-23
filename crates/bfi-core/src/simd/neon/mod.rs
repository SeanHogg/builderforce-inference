//! NEON kernels (aarch64, where NEON is baseline). Two tables differ only in the byte
//! dot under the integer tiles: [`KERNELS_DOTPROD`] (`sdot`) when the CPU reports
//! `dotprod` at runtime ([`best`]), else [`KERNELS`] (`smull` + `sadalp`).
//!
//! - [`float`]: the f32 dot and `axpy`.
//! - [`q8`]: `Q8_0` / `Q1_0` weights over `Q8_0` activations (integer tiles and the
//!   8-row group kernel over `simd::repack`ed rows).
//! - [`kquant`]: `Q4_K` / `Q6_K` weights over `Q8_K` activations (integer tiles).
//! - [`idot`]: the two byte dots.

use bfi_gguf::{f16_to_f32, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

use super::act::{BlockQ8K, BlockQ8_0};
use super::repack::{
    repack_q1_0, repack_q8_0, GROUP_ROWS, Q1_0_GROUP_MIN_TOKENS, Q8_0_GROUP_MIN_TOKENS,
};
use super::{GroupDot, Kernels, QuantDot, QuantTile, SimdLevel};

mod float;
mod idot;
mod kquant;
mod q8;

use idot::{Mull, Sdot};
use kquant::{q4_k_tile, q6_k_tile};
use q8::{q1_0_tile, q8_0_tile, q8_group};

/// The dotprod table when the CPU has `sdot`, else the baseline one.
pub(super) fn best() -> &'static Kernels {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        &KERNELS_DOTPROD
    } else {
        &KERNELS
    }
}

/// The four tile entries of one byte dot (`$q1`, `$q8`, `$q4k`, `$q6k` dispatchers,
/// `$grp` the group kernel).
macro_rules! tiles {
    ($q1:ident, $q8:ident, $q4k:ident, $q6k:ident, $grp:ident) => {
        &[
            QuantDot {
                type_id: TYPE_Q1_0,
                tile: QuantTile::Q8_0(
                    $q1,
                    GroupDot {
                        repack: repack_q1_0,
                        dot: $grp,
                        min_tokens: Q1_0_GROUP_MIN_TOKENS,
                    },
                ),
                max_tokens: 8,
            },
            QuantDot {
                type_id: TYPE_Q8_0,
                tile: QuantTile::Q8_0(
                    $q8,
                    GroupDot {
                        repack: repack_q8_0,
                        dot: $grp,
                        min_tokens: Q8_0_GROUP_MIN_TOKENS,
                    },
                ),
                max_tokens: 8,
            },
            QuantDot {
                type_id: TYPE_Q4_K,
                tile: QuantTile::Q8K($q4k),
                max_tokens: 4,
            },
            QuantDot {
                type_id: TYPE_Q6_K,
                tile: QuantTile::Q8K($q6k),
                max_tokens: 4,
            },
        ]
    };
}

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[],
    tiles: tiles!(mull_q1_0, mull_q8_0, mull_q4_k, mull_q6_k, mull_group),
};

pub(super) static KERNELS_DOTPROD: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[],
    tiles: tiles!(sdot_q1_0, sdot_q8_0, sdot_q4_k, sdot_q6_k, sdot_group),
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

fn mull_group(packed: &[u8], xs: &[BlockQ8_0], out: &mut [f32; GROUP_ROWS]) {
    // SAFETY: see above — `Mull` is baseline NEON.
    unsafe { q8_group::<Mull>(packed, xs, out) }
}
fn sdot_group(packed: &[u8], xs: &[BlockQ8_0], out: &mut [f32; GROUP_ROWS]) {
    // SAFETY: see above — this entry is only in the `dotprod` table.
    unsafe { q8_group_dp(packed, xs, out) }
}
/// SAFETY (caller): the CPU has `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q8_group_dp(packed: &[u8], xs: &[BlockQ8_0], out: &mut [f32; GROUP_ROWS]) {
    // SAFETY: `dotprod` is enabled here.
    unsafe { q8_group::<Sdot>(packed, xs, out) }
}
tile_dispatch!(mull_q1_0, BlockQ8_0, q1_0_tile, Mull);
tile_dispatch!(mull_q8_0, BlockQ8_0, q8_0_tile, Mull);
tile_dispatch!(mull_q4_k, BlockQ8K, q4_k_tile, Mull);
tile_dispatch!(mull_q6_k, BlockQ8K, q6_k_tile, Mull);
tile_dispatch!(sdot_q1_0, BlockQ8_0, q1_0_dp, Sdot);
tile_dispatch!(sdot_q8_0, BlockQ8_0, q8_0_dp, Sdot);
tile_dispatch!(sdot_q4_k, BlockQ8K, q4_k_dp, Sdot);
tile_dispatch!(sdot_q6_k, BlockQ8K, q6_k_dp, Sdot);

/// The `dotprod`-enabled instantiations: the generic tile bodies inline here, so their
/// `sdot` (itself a `dotprod` function) inlines too.
macro_rules! dotprod_tile {
    ($name:ident, $kernel:ident, $blk:ty) => {
        /// SAFETY (caller): the CPU has `dotprod`.
        #[target_feature(enable = "dotprod")]
        unsafe fn $name<D: idot::I8Dot, const T: usize>(
            row: &[u8],
            xs: &[$blk],
            stride: usize,
            out: &mut [f32],
        ) {
            // SAFETY: `dotprod` is enabled here, so `D = Sdot` is supported.
            unsafe { $kernel::<D, T>(row, xs, stride, out) }
        }
    };
}
dotprod_tile!(q1_0_dp, q1_0_tile, BlockQ8_0);
dotprod_tile!(q8_0_dp, q8_0_tile, BlockQ8_0);
dotprod_tile!(q4_k_dp, q4_k_tile, BlockQ8K);
dotprod_tile!(q6_k_dp, q6_k_tile, BlockQ8K);

/// The little-endian f16 at `b[off..off + 2]`, widened exactly.
#[inline(always)]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[cfg(test)]
mod tests {
    use super::super::tests::assert_row_kernels_match_reference;
    use super::super::tile_tests::assert_tiles_match_reference;
    use super::*;

    #[test]
    fn neon_kernels_match_their_scalar_references() {
        assert_row_kernels_match_reference(&KERNELS);
    }

    #[test]
    fn neon_tiles_match_the_dequantized_references_at_every_width() {
        assert_tiles_match_reference(&KERNELS);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            assert_tiles_match_reference(&KERNELS_DOTPROD);
        }
    }
}
