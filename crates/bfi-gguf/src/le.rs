//! Little-endian 4-byte words ↔ bytes: the one codec for every host buffer of f32 /
//! u32 values — GGUF F32 data, device uploads and readbacks, stored embedding blobs.

/// A 4-byte value stored little-endian.
pub trait LeWord: Copy {
    fn le_bytes(self) -> [u8; 4];
}

impl LeWord for f32 {
    #[inline(always)]
    fn le_bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

impl LeWord for u32 {
    #[inline(always)]
    fn le_bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

/// `v` as little-endian bytes, 4 per value.
pub fn le_bytes_of<T: LeWord>(v: &[T]) -> Vec<u8> {
    v.iter().flat_map(|x| x.le_bytes()).collect()
}

/// The little-endian f32s in `b`, one per whole 4 bytes (a trailing partial word is
/// ignored).
pub fn f32s_from_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_one_le_codec_round_trips_f32_and_u32_words() {
        let v = [1.5f32, -0.0, f32::MIN_POSITIVE, 3.0e38];
        let bytes = le_bytes_of(&v);
        let old: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(bytes, old);
        let back = f32s_from_le(&bytes);
        assert_eq!(back.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(le_bytes_of(&[0x0403_0201u32]), vec![1, 2, 3, 4]);
        assert_eq!(f32s_from_le(&[0, 0, 128, 63, 9]), vec![1.0], "a trailing partial word is ignored");
    }
}
