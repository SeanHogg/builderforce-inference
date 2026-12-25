//! The CPU backend's one `expf` ([`exp`]), so that every `exp` it takes (softmax, SwiGLU,
//! sigmoid, softplus, the gated delta net's decay) gives the same bits whichever table runs
//! and whatever libm the platform has. Its other libm calls are still the platform's:
//! softplus's `ln_1p` and the rotary angles' `sin_cos`. The scalar loops call [`exp`], and
//! the vector kernels (`x86::exp256`, `x86::exp512`, `neon::expf`) are the same f64 operations
//! lane by lane.
//!
//! It is the published table-driven `expf` of Arm's optimized-routines: `x·32/ln 2 = k + r`,
//! a 32-entry table of `2^(k/32)` and a cubic in `r`, all in f64, rounded once to f32.
//! glibc's `expf` (what `f32::exp` calls on Linux) is that routine too, and [`exp`] fuses
//! and rounds where glibc's build for the CPU does, so on glibc its bits are `f32::exp`'s.
//! (On x86_64 glibc fuses exactly where a CPU has FMA and AVX2, by `ifunc-fma.h` of its 2.27
//! and 2.39 sources: its `expf` has no FMA4 build, so an FMA4 CPU without AVX2 runs the
//! unfused one there as here. No such CPU was tested.)
//! Windows, macOS, musl and wasm have another `expf`: there a result can differ from
//! `f32::exp` in the last bit.
//!
//! The constants are from optimized-routines (MIT); see `THIRD_PARTY_NOTICES` at the
//! repository root.

/// `bits(2^(i/32)) − (i << 47)`: adding `k << 47` gives `2^(k/32)` for `i = k mod 32`.
pub(super) static EXP2_32: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];
/// `32 / ln 2`, and the cubic's coefficients for `r` in 1/32 units.
pub(super) const INV_LN2_32: f64 = f64::from_bits(0x4047_1547_652b_82fe);
pub(super) const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
pub(super) const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
pub(super) const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);
/// Above `ln(2^128)`, where every `exp` is infinite as an f32.
const EXP_HI: f32 = 128.0;
/// `1.5 · 2^52`: adding it rounds to an integer held in the low mantissa bits.
pub(super) const SHIFT: f64 = 6_755_399_441_055_744.0;
/// Below `ln(2^-150)`, where every `exp` rounds to 0; keeps `k` in the table's range.
pub(super) const EXP_LO: f32 = -110.0;

/// `e^x`: +∞ past the f32 range, 0 below it, NaN for a NaN.
#[inline]
pub(crate) fn exp(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        /// SAFETY (caller): the CPU has FMA.
        #[target_feature(enable = "fma")]
        unsafe fn fused(x: f32) -> f32 {
            exp_with::<true>(x)
        }
        if is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx2") {
            // SAFETY: detected just above.
            return unsafe { fused(x) };
        }
    }
    exp_with::<{ cfg!(target_arch = "aarch64") }>(x)
}

/// [`exp`], its products and sums fused with `FUSED` (a CPU without the instruction would
/// call a slow software `fma`; glibc has the unfused build for it too).
#[inline(always)]
fn exp_with<const FUSED: bool>(x: f32) -> f32 {
    #[inline(always)]
    fn fma<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
        if FUSED { a.mul_add(b, c) } else { a * b + c }
    }
    // A NaN stays one through `clamp`, and through `r`.
    let x = f64::from(x.clamp(EXP_LO, EXP_HI));
    let (k, r) = if cfg!(target_arch = "aarch64") {
        let z = INV_LN2_32 * x;
        (z.round() as i64 as u64, z - z.round())
    } else {
        let kd = fma::<FUSED>(INV_LN2_32, x, SHIFT);
        (kd.to_bits(), fma::<FUSED>(INV_LN2_32, x, -(kd - SHIFT)))
    };
    let s = f64::from_bits(EXP2_32[k as usize % EXP2_32.len()].wrapping_add(k << 47));
    let z = fma::<FUSED>(C0, r, C1);
    let y = fma::<FUSED>(C2, r, 1.0);
    (fma::<FUSED>(z, r * r, y) * s) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every 7919th f32 of each sign up to past the range's ends.
    fn sweep() -> impl Iterator<Item = f32> {
        (0..=0x4310_0000u32).step_by(7919).map(f32::from_bits).flat_map(|v| [v, -v])
    }

    #[test]
    fn the_shared_exp_is_the_platforms_within_an_ulp_and_its_bits_on_glibc() {
        let glibc = cfg!(all(target_os = "linux", target_env = "gnu"));
        for x in sweep() {
            let (got, want) = (exp(x), x.exp());
            let ulps = got.to_bits().abs_diff(want.to_bits());
            assert!(ulps <= u32::from(!glibc), "exp({x}) = {got}, the platform's {want}");
        }
    }

    #[test]
    fn the_shared_exp_keeps_the_special_values() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp(f32::MIN).to_bits(), 0);
        assert_eq!([exp(f32::INFINITY), exp(f32::MAX), exp(88.8)], [f32::INFINITY; 3]);
        assert!(exp(f32::NAN).is_nan());
    }
}
