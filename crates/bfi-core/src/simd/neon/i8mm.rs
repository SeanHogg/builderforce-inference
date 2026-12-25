//! `smmla` (`FEAT_I8MM`, Armv8.6, on Neoverse N2 / V1 / V2), the instruction of the q8
//! prefill groups (`super::i8mm_group`).
//!
//! `smmla Vd.4s, Vn.16b, Vm.16b` adds the 2×2 int32 product of the 2×8 int8 matrix in
//! `Vn` (row `i` = bytes `8i..8i+8`) and the 8×2 matrix in `Vm` (column `j` = bytes
//! `8j..8j+8`): `d[2i + j] += Σ_k n[8i + k] · m[8j + k]`. It pays off with two tokens: one
//! token leaves half its multiply-adds on a duplicated column, and a one-token `Q8_0` pass
//! on it measured slower than `sdot` (68.9 against 71.8 tok/s, ranges apart, Neoverse N2,
//! CI run 51721454556), so decode has none.
//!
//! Inline asm, like `sdot` (both written by `super::idot::acc_insn!`): the `vmmlaq_s32`
//! intrinsic is behind the unstable `stdarch_neon_i8mm` feature.

use core::arch::aarch64::*;

use super::idot::acc_insn;

acc_insn!(
    /// `acc + Vn · Vm` as 2×8 by 8×2 int8 matrices (lane `2i + j` = row `i` of `n` · column
    /// `j` of `m`, 8 bytes each), exact in i32.
    pub(super) smmla, "i8mm", "smmla"
);

#[cfg(test)]
#[path = "i8mm_tests.rs"]
mod tests;
