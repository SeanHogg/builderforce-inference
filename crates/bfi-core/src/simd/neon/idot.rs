//! The signed-byte dot every NEON integer kernel is built on, in two implementations:
//! [`Sdot`] (`sdot`, the `dotprod` extension, Armv8.2+) and [`Mull`] (`smull` +
//! pairwise adds, baseline NEON). Both put the exact sum of bytes `4i..4i+4` in lane `i`
//! (the `sdot` lane layout the 8-row group kernel needs), so they agree bit for bit.
//! [`acc_insn!`] writes the asm wrapper of such an instruction once (`sdot`, `smmla`).

use core::arch::aarch64::*;

/// `acc[i] + Σ_{j<4} a[4i+j]·b[4i+j]` for the four i32 lanes `i`.
pub(super) trait I8Dot {
    /// SAFETY (caller): the CPU supports the implementation's instructions.
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t;
}

/// Lane `i` = the total of `d[i]`'s four lanes (two rounds of pairwise adds).
#[inline(always)]
pub(super) fn totals4(d: [int32x4_t; 4]) -> int32x4_t {
    // SAFETY: baseline NEON.
    unsafe { vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3])) }
}

/// Baseline NEON: widening multiplies, then two rounds of pairwise adds.
pub(super) struct Mull;

impl I8Dot for Mull {
    #[inline(always)]
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let lo = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        let hi = vpaddlq_s16(vmull_high_s8(a, b));
        vaddq_s32(acc, vpaddq_s32(lo, hi))
    }
}

/// `sdot` (`FEAT_DotProd`). `vdotq_s32` is not stable Rust yet, so this is the one
/// instruction as inline asm in a `dotprod` function, which inlines into the
/// `dotprod`-enabled kernel wrappers ([`super::KERNELS_DOTPROD`]).
pub(super) struct Sdot;

impl I8Dot for Sdot {
    #[inline(always)]
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // SAFETY: the caller guarantees `dotprod`.
        unsafe { sdot(acc, a, b) }
    }
}

/// `$(vis) unsafe fn $name(acc, a, b)`: the one i32-accumulating byte instruction `$insn
/// Vd.4s, Vn.16b, Vm.16b` as inline asm in a `$feature` function (its intrinsic is not
/// stable Rust), so it inlines into a body with the feature on. `sdot` here, `smmla` in
/// `super::i8mm`. SAFETY (caller of the function): the CPU has `$feature`.
macro_rules! acc_insn {
    ($(#[$doc:meta])* $vis:vis $name:ident, $feature:literal, $insn:literal) => {
        $(#[$doc])*
        #[inline]
        #[target_feature(enable = $feature)]
        $vis unsafe fn $name(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
            // SAFETY: the instruction only reads its vector operands and writes `acc`; its
            // feature is enabled for this function.
            unsafe {
                core::arch::asm!(
                    concat!($insn, " {acc:v}.4s, {a:v}.16b, {b:v}.16b"),
                    acc = inout(vreg) acc,
                    a = in(vreg) a,
                    b = in(vreg) b,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            acc
        }
    };
}

pub(super) use acc_insn;

acc_insn!(
    /// `acc[i] + Σ_{j<4} a[4i+j]·b[4i+j]` (`sdot`).
    pub(super) sdot, "dotprod", "sdot"
);

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes<D: I8Dot>(a: &[i8; 16], b: &[i8; 16]) -> [i32; 4] {
        let mut out = [0i32; 4];
        // SAFETY: 16-byte arrays and a 4-lane output; `Mull` is baseline and `Sdot` is
        // only called below after detection.
        unsafe {
            let v = D::dot(vdupq_n_s32(7), vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr()));
            vst1q_s32(out.as_mut_ptr(), v);
        }
        out
    }

    #[test]
    fn both_dots_sum_each_group_of_four_bytes_exactly() {
        let a: [i8; 16] = core::array::from_fn(|i| (i as i8).wrapping_mul(37).wrapping_sub(100));
        let b: [i8; 16] = core::array::from_fn(|i| if i % 3 == 0 { -127 } else { 127 - i as i8 });
        let want: [i32; 4] = core::array::from_fn(|i| {
            7 + (4 * i..4 * i + 4)
                .map(|j| a[j] as i32 * b[j] as i32)
                .sum::<i32>()
        });
        assert_eq!(lanes::<Mull>(&a, &b), want);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            assert_eq!(lanes::<Sdot>(&a, &b), want);
        }
    }
}
