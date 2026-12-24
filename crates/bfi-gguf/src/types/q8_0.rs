use super::codes::q8_0_codes;
use super::dot::{dequant_codes, vec_dot_dequant};

/// Q8_0: `ggml_half d` + 32 int8 qs. value = qs[i] * d.
pub fn dequant_q8_0(block: &[u8], out: &mut [f32]) {
    dequant_codes::<32>(block, &mut out[..32], q8_0_codes)
}

pub fn vec_dot_q8_0(block: &[u8], y: &[f32]) -> f32 {
    vec_dot_dequant::<32>(block, y, dequant_q8_0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::f32_to_f16;

    #[test]
    fn q8_0_identity_at_d1() {
        let mut b = [0u8; 34];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[2] = 5u8;
        b[3] = (-3i8) as u8;
        let mut out = [0.0f32; 32];
        dequant_q8_0(&b, &mut out);
        assert!((out[0] - 5.0).abs() < 1e-3);
        assert!((out[1] + 3.0).abs() < 1e-3);
    }
}
