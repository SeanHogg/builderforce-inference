//! f16 ↔ f32 four at a time with `fcvtl` / `fcvtn`. Both are base AdvSIMD, so every aarch64
//! CPU has them, also one without `FEAT_FP16` (where the `half` crate converts in software).
//! The f16 vector type is not stable Rust, so each instruction is asm.

use core::arch::aarch64::*;

/// Four f16 (the `u16` lanes of `bits`, lane 0 lowest) widened exactly.
#[inline(always)]
pub fn f16x4(bits: u64) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: `fcvtl` only reads its vector operand and writes `out`; NEON is baseline.
    unsafe {
        core::arch::asm!(
            "fcvtl {o:v}.4s, {h:v}.4h",
            o = lateout(vreg) out,
            h = in(vreg) vcreate_s16(bits),
            // Not `preserves_flags`: a signalling NaN sets FPSR.IOC.
            options(pure, nomem, nostack),
        );
    }
    out
}

/// Four f32 rounded to f16 (nearest, ties to even), lane 0 in the lowest 16 bits.
#[inline(always)]
fn to_f16x4(x: float32x4_t) -> u64 {
    let out: uint16x4_t;
    // SAFETY: `fcvtn` only reads its vector operand and writes `out`; NEON is baseline.
    unsafe {
        core::arch::asm!(
            "fcvtn {o:v}.4h, {x:v}.4s",
            o = lateout(vreg) out,
            x = in(vreg) x,
            // Not `preserves_flags`: rounding sets FPSR's cumulative bits.
            options(pure, nomem, nostack),
        );
        vget_lane_u64::<0>(vreinterpret_u64_u16(out))
    }
}

/// Little-endian f16 `bytes` widened into `out`, two bytes a value.
pub(super) fn widen(bytes: &[u8], out: &mut [f32]) {
    let four = |b: [u8; 8]| {
        let mut v = [0.0f32; 4];
        // SAFETY: `v` holds the four values stored.
        unsafe { vst1q_f32(v.as_mut_ptr(), f16x4(u64::from_le_bytes(b))) };
        v
    };
    let (mut b4, mut o4) = (bytes.chunks_exact(8), out.chunks_exact_mut(4));
    for (b, o) in b4.by_ref().zip(o4.by_ref()) {
        o.copy_from_slice(&four(core::array::from_fn(|i| b[i])));
    }
    let (b, o) = (b4.remainder(), o4.into_remainder());
    let mut last = [0u8; 8];
    last[..b.len()].copy_from_slice(b);
    o.copy_from_slice(&four(last)[..o.len()]);
}

/// `x` rounded into little-endian f16 `out`, two bytes a value.
pub(super) fn narrow(x: &[f32], out: &mut [u8]) {
    // SAFETY: the four values loaded are `v`'s.
    let four = |v: [f32; 4]| to_f16x4(unsafe { vld1q_f32(v.as_ptr()) }).to_le_bytes();
    let (mut x4, mut o4) = (x.chunks_exact(4), out.chunks_exact_mut(8));
    for (x, o) in x4.by_ref().zip(o4.by_ref()) {
        o.copy_from_slice(&four(core::array::from_fn(|i| x[i])));
    }
    let (x, o) = (x4.remainder(), o4.into_remainder());
    let mut last = [0.0f32; 4];
    last[..x.len()].copy_from_slice(x);
    o.copy_from_slice(&four(last)[..o.len()]);
}
