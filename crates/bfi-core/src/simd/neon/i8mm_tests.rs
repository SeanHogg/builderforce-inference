//! `smmla` against the scalar 2×2 product (skipped on a CPU without `i8mm`).

use core::arch::aarch64::*;

use super::smmla;

#[test]
fn smmla_is_the_exact_two_by_two_product_of_eight_byte_rows_and_columns() {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return crate::skip_test("i8mm not detected");
    }
    const ROW: [i8; 8] = [-128, 127, -1, 0, 5, -77, 100, -128];
    let n: [i8; 16] = core::array::from_fn(|i| ROW[i % 8].wrapping_add((i / 8) as i8));
    let m: [i8; 16] = core::array::from_fn(|i| if i % 3 == 0 { -128 } else { 127 - i as i8 });
    let acc0 = [1, -2, 3, i32::MIN / 2];
    let want: [i32; 4] = core::array::from_fn(|l| {
        let (i, j) = (l / 2, l % 2);
        acc0[l] + (0..8).map(|k| i32::from(n[8 * i + k]) * i32::from(m[8 * j + k])).sum::<i32>()
    });
    let mut got = [0i32; 4];
    // SAFETY: `i8mm` was detected; 16-byte inputs and a 4-lane output.
    unsafe {
        let v = smmla(vld1q_s32(acc0.as_ptr()), vld1q_s8(n.as_ptr()), vld1q_s8(m.as_ptr()));
        vst1q_s32(got.as_mut_ptr(), v);
    }
    assert_eq!(got, want);
}
