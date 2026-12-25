/// BF16: 2 bytes a weight, the top 16 bits of IEEE-754 f32; any number of weights, `out` one value each.
pub fn dequant_bf16(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), 2 * out.len(), "dequant_bf16: {} B into {} values", bytes.len(), out.len());
    for (o, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *o = crate::f16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    }
}
