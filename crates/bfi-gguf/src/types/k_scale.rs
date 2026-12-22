//! Shared K-quant scale/min nibble unpack (`get_scale_min_k4`).

/// The 6-bit `(scale, min)` of K-quant sub-block `j` (0..8) from a block's 12 packed
/// scale bytes.
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}
