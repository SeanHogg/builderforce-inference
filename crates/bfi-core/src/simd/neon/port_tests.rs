//! The port-limit loop of `simd::gmacs_tests` on aarch64: `smmla` (32 multiply-adds), or
//! `sdot` (16) without `i8mm`, over 16 independent accumulators in registers.

use core::arch::aarch64::*;
use std::hint::black_box;

use super::i8mm::smmla;
use super::idot::sdot;

const ACCS: usize = 16;

macro_rules! port_loop {
    ($name:ident, $feature:literal, $insn:ident) => {
        #[target_feature(enable = "neon", enable = $feature)]
        fn $name(rounds: usize) {
            let (a, b) = (vdupq_n_s8(black_box(3)), vdupq_n_s8(black_box(5)));
            let mut s = [vdupq_n_s32(0); ACCS];
            for _ in 0..rounds {
                for s in &mut s {
                    // SAFETY: the feature is enabled for this function.
                    *s = unsafe { $insn(*s, a, b) };
                }
            }
            black_box(s);
        }
    };
}
port_loop!(mmla, "i8mm", smmla);
port_loop!(dot, "dotprod", sdot);

/// Multiply-adds per call and the loop of `rounds` rounds; `None` without either feature.
pub(in crate::simd) fn port_dots(rounds: usize) -> Option<(usize, Box<dyn FnMut()>)> {
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        // SAFETY: detected just above.
        Some((32 * ACCS * rounds, Box::new(move || unsafe { mmla(rounds) })))
    } else if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: detected just above.
        Some((16 * ACCS * rounds, Box::new(move || unsafe { dot(rounds) })))
    } else {
        None
    }
}
