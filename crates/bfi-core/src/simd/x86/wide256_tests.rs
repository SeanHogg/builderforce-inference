//! The 256-bit 16-row kernels at every register-tile width (`simd::wide_width_tests`), on
//! every CPU that runs them, whichever table it picks.

use super::super::{available, vnni::avx_vnni as has_avx_vnni};
use super::*;
use crate::simd::tests::skip_note;
use crate::simd::wide::WideFn;
use crate::simd::wide_width_tests::{assert_every_width_gives_the_same_bits, time_widths, Widths};

macro_rules! at_widths {
    ($entry:ident, $tile:ty) => {
        [$entry::<$tile, 2>, $entry::<$tile, 4>, $entry::<$tile, 6>, $entry::<$tile, 8>]
    };
}

fn avx2_widths(g: &WideGroup) -> [WideFn; 4] {
    match g.type_id {
        TYPE_Q8_0 => at_widths!(avx2, Q8<Signed>),
        TYPE_Q4_K => at_widths!(avx2, K<Pairs<8>, false>),
        TYPE_Q5_K => at_widths!(avx2, K<Pairs<4>, false>),
        TYPE_Q6_K => at_widths!(avx2, K<Pairs<2>, true>),
        _ => at_widths!(avx2, Q8<PlusOne>),
    }
}

fn avx_vnni_widths(g: &WideGroup) -> [WideFn; 4] {
    match g.type_id {
        TYPE_Q4_K => at_widths!(avx_vnni, K<VnniMadd, false>),
        TYPE_Q5_K => at_widths!(avx_vnni, K<VnniMul<8>, false>),
        TYPE_Q6_K => at_widths!(avx_vnni, K<VnniMul<4>, true>),
        _ => at_widths!(avx_vnni, Q8<Plus128>),
    }
}

/// `check(name, table, widths)` for each table this CPU runs.
fn each_table(check: fn(&str, &[WideGroup], Widths)) {
    if available() {
        check("AVX2", &AVX2, avx2_widths);
    } else {
        skip_note("AVX2+FMA+F16C not detected");
    }
    if has_avx_vnni() {
        check("AVX-VNNI", &AVX_VNNI, avx_vnni_widths);
    } else {
        skip_note("AVX-VNNI not detected");
    }
}

#[test]
fn every_register_tile_width_gives_the_same_bits() {
    each_table(|_, groups, widths| assert_every_width_gives_the_same_bits(groups, widths));
}

/// `cargo test --release -p bfi-core time_prefill_gmacs -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_prefill_gmacs_by_register_tile_width() {
    each_table(time_widths);
}
