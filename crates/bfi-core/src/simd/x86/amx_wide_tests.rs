//! The two weight planes against the products they stand for; the kernels over them are checked by
//! `simd::prefill_tests`.

use super::*;
use crate::skip_test;

/// `64 · h + l = a · (u − ZERO)` for every code `u` below `codes` under every scale of `scales`.
/// Returns the largest `h`. SAFETY (caller): AVX-512 VNNI was detected.
unsafe fn check<const ZERO: i8>(scales: std::ops::RangeInclusive<i16>, codes: u8) -> i8 {
    let mut most = i8::MIN;
    for scale in scales {
        for first in (0..codes).step_by(4) {
            let mut t = KBlock16::ZERO;
            for a in t.0[k_a(WIDE_ROWS)..k_b(WIDE_ROWS)].chunks_exact_mut(2) {
                a.copy_from_slice(&scale.to_le_bytes());
            }
            for (i, u) in t.0[k_q(WIDE_ROWS)..].iter_mut().enumerate() {
                *u = first + (i % 4) as u8;
            }
            let mut g = vec![0u8; K_BYTES];
            // SAFETY: the caller's.
            unsafe { t.split::<ZERO>(&mut g) };
            for (i, (&h, &l)) in g[H..H + PLANE].iter().zip(&g[L..L + PLANE]).enumerate() {
                let want = i32::from(scale) * (i32::from(first) + (i % 4) as i32 - i32::from(ZERO));
                assert!(l < 64, "scale {scale} code {}: l = {l}", first as usize + i % 4);
                assert_eq!(64 * i32::from(h as i8) + i32::from(l), want, "scale {scale} code {}", first as usize + i % 4);
                most = most.max(h as i8);
            }
        }
    }
    most
}

#[test]
fn the_planes_hold_every_scaled_code_up_to_64_in_the_high_one() {
    if !super::super::vnni::avx512_vnni() {
        return skip_test("AVX-512 VNNI not detected; the AMX planes were not checked");
    }
    // SAFETY (both): detected above.
    unsafe {
        // Q6_K: signed scales, codes of 6 bits less 32. Code 0 at scale −128 is 4096 = 64 · 64.
        assert_eq!(check::<32>(-128..=127, 64), 64);
        // Q4_K and Q5_K: scales of 6 bits, codes of up to 5.
        check::<0>(0..=63, 32);
    }
}
