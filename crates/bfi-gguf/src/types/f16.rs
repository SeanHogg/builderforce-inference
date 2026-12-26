use crate::f16::f16_le_to_f32;

/// F16: 2 bytes a weight, IEEE-754 binary16; any number of weights.
pub fn dequant_f16(bytes: &[u8], out: &mut [f32]) {
    f16_le_to_f32(bytes, &mut out[..bytes.len() / 2]);
}
