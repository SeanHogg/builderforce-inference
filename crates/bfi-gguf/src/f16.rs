#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
use neon as vector;
#[cfg(target_arch = "aarch64")]
pub use neon::f16x4;
#[cfg(not(target_arch = "aarch64"))]
mod runs;
#[cfg(not(target_arch = "aarch64"))]
use runs as vector;

/// IEEE-754 binary16 → f32. Uses the `half` crate so the conversion matches
/// every other GGUF reader that goes through `ggml_fp16_to_fp32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

/// [`f16_to_f32`] of every little-endian f16 of `bytes`, with the CPU's vector conversion
/// (`fcvtl` on every aarch64, F16C where the x86 CPU has it).
pub fn f16_le_to_f32(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), 2 * out.len(), "f16_le_to_f32: {} B into {} values", bytes.len(), out.len());
    vector::widen(bytes, out);
}

/// [`f32_to_f16`] of every value of `x`, little-endian (`fcvtn`, F16C).
pub fn f32_to_f16_le(x: &[f32], out: &mut [u8]) {
    assert_eq!(out.len(), 2 * x.len(), "f32_to_f16_le: {} values into {} B", x.len(), out.len());
    vector::narrow(x, out);
}

/// bfloat16 is the top 16 bits of an IEEE-754 f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

pub fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Says so when this CPU has no vector conversion, so a pass covers the software path only.
    fn note_without_vectors() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if !std::is_x86_feature_detected!("f16c") {
            eprintln!("note: F16C not detected; the slice conversions were checked in software only");
        }
    }

    #[test]
    fn a_slice_of_f16_widens_to_the_bits_of_each_value_alone() {
        note_without_vectors();
        // Every f16: subnormals, infinities and NaN payloads too; then lengths around a run.
        let all: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        for n in [1 << 16, 0, 1, 3, 7, 63, 69] {
            let at = (1 << 16) - n;
            let mut out = vec![0.0f32; n];
            f16_le_to_f32(&all[2 * at..], &mut out);
            for (i, v) in out.iter().enumerate() {
                let h = (at + i) as u16;
                assert_eq!(v.to_bits(), f16_to_f32(h).to_bits(), "f16 {h:#06x}");
                // What a CPU without a conversion instruction computes.
                assert_eq!(v.to_bits(), half::f16::from_bits(h).to_f32_const().to_bits(), "f16 {h:#06x} in software");
            }
        }
    }

    #[test]
    fn a_slice_of_f32_narrows_to_the_bits_of_each_value_alone() {
        note_without_vectors();
        // Every f16 as f32 and the midpoint to the next one (the ties, subnormals' too), a
        // step on both sides of each, and values past either end of the f16 range.
        let mut x: Vec<f32> = (0..=u16::MAX)
            .flat_map(|h| {
                let (v, next) = (f16_to_f32(h), f16_to_f32(h.wrapping_add(1)));
                [v, (v + next) / 2.0].into_iter().flat_map(|v| [-1i32, 0, 1].map(|step| f32::from_bits(v.to_bits().wrapping_add_signed(step))))
            })
            .collect();
        x.extend([f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45, -1e-45, 65519.9, 65520.0, f32::INFINITY, f32::NEG_INFINITY]);
        let mut out = vec![0u8; 2 * x.len()];
        f32_to_f16_le(&x, &mut out);
        for (v, b) in x.iter().zip(out.chunks_exact(2)) {
            let got = u16::from_le_bytes([b[0], b[1]]);
            assert_eq!(got, f32_to_f16(*v), "{v} ({:#010x})", v.to_bits());
            assert_eq!(got, half::f16::from_f32_const(*v).to_bits(), "{v} ({:#010x}) in software", v.to_bits());
        }
        for n in [0, 1, 3, 7, 63, 69] {
            let mut part = vec![0u8; 2 * n];
            f32_to_f16_le(&x[..n], &mut part);
            assert_eq!(part, out[..2 * n], "{n} values");
        }
    }
}
