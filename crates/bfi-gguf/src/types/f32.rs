/// F32: 4 bytes a weight, little-endian IEEE-754; any number of weights, `out` one value each.
pub fn dequant_f32(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), 4 * out.len(), "dequant_f32: {} B into {} values", bytes.len(), out.len());
    for (o, b) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
}
