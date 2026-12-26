//! f16 ↔ f32 through the `half` crate's slice conversions (F16C where the CPU has it, else
//! in software), a run of values at a time.

use half::f16;
use half::slice::HalfFloatSliceExt;

/// Values per slice conversion.
const RUN: usize = 64;

/// Little-endian f16 `bytes` widened into `out`, two bytes a value.
pub(super) fn widen(bytes: &[u8], out: &mut [f32]) {
    let mut run = [f16::ZERO; RUN];
    for (b, o) in bytes.chunks(2 * RUN).zip(out.chunks_mut(RUN)) {
        let run = &mut run[..o.len()];
        for (h, b) in run.iter_mut().zip(b.chunks_exact(2)) {
            *h = f16::from_le_bytes([b[0], b[1]]);
        }
        run.convert_to_f32_slice(o);
    }
}

/// `x` rounded into little-endian f16 `out`, two bytes a value.
pub(super) fn narrow(x: &[f32], out: &mut [u8]) {
    let mut run = [f16::ZERO; RUN];
    for (x, o) in x.chunks(RUN).zip(out.chunks_mut(2 * RUN)) {
        let run = &mut run[..x.len()];
        run.convert_from_f32_slice(x);
        for (h, o) in run.iter().zip(o.chunks_exact_mut(2)) {
            o.copy_from_slice(&h.to_le_bytes());
        }
    }
}
