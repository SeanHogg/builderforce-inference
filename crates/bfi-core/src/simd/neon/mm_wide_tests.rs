//! The `smmla` 16-row kernels at every register-tile width (`simd::wide_width_tests`).

use super::super::has_i8mm;
use super::*;
use crate::simd::tests::skip_note;
use crate::simd::wide::WideFn;
use crate::simd::wide_width_tests::{assert_every_width_gives_the_same_bits, time_widths};

fn widths(g: &WideGroup) -> [WideFn; 4] {
    match g.type_id {
        TYPE_Q4_K | TYPE_Q5_K => [k_mm::<8, 2>, k_mm::<8, 4>, k_mm::<8, 6>, k_mm::<8, 8>],
        TYPE_Q6_K => [k_mm::<16, 2>, k_mm::<16, 4>, k_mm::<16, 6>, k_mm::<16, 8>],
        _ => [q8_mm::<2>, q8_mm::<4>, q8_mm::<6>, q8_mm::<8>],
    }
}

#[test]
fn every_register_tile_width_gives_the_same_bits() {
    if !has_i8mm() {
        return skip_note("i8mm not detected");
    }
    assert_every_width_gives_the_same_bits(&WIDE, widths);
}

/// `cargo test --release -p bfi-core time_prefill_gmacs -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_prefill_gmacs_by_register_tile_width() {
    if !has_i8mm() {
        return skip_note("i8mm not detected");
    }
    time_widths("i8mm", &WIDE, widths);
}
