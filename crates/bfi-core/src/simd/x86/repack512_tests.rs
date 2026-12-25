//! Every AVX-512 repack against the scalar layout functions, byte for byte.

use super::super::vnni::avx512_vnni;
use super::super::vnni_wide::repack_u8;
use super::*;
use crate::simd::prefill_tests::assert_refused;
use crate::simd::repack::repack_k;
use crate::simd::tests::skip_note;
use bfi_gguf::{lookup_type, q1_0_codes, q8_0_codes, synthetic_blocks, unpack_q4_k, unpack_q5_k, unpack_q6_k, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

type Repack = fn(&[&[u8]], &mut [u8]);

#[test]
fn every_repack_writes_the_scalar_layouts_bytes() {
    if !avx512_vnni() {
        return skip_note("AVX-512 VNNI not detected");
    }
    // SAFETY (every closure): detected just above.
    let cases: [(u32, usize, Repack, Repack); 5] = [
        (TYPE_Q8_0, Q8_BYTES, |r, o| unsafe { q8_0(r, o) }, |r, o| repack_u8::<WIDE_ROWS>(r, BLOCK_Q8_0_BYTES, QK8_0, q8_0_codes, o)),
        (TYPE_Q1_0, 4 * Q8_BYTES, |r, o| unsafe { q1_0(r, o) }, |r, o| repack_u8::<WIDE_ROWS>(r, BLOCK_Q1_0_BYTES, QK1_0, q1_0_codes, o)),
        (TYPE_Q4_K, K_BYTES, |r, o| unsafe { q4_k(r, o) }, |r, o| repack_k::<WIDE_ROWS>(r, BLOCK_Q4_K_BYTES, unpack_q4_k, o)),
        (TYPE_Q5_K, K_BYTES, |r, o| unsafe { q5_k(r, o) }, |r, o| repack_k::<WIDE_ROWS>(r, BLOCK_Q5_K_BYTES, unpack_q5_k, o)),
        (TYPE_Q6_K, K_BYTES, |r, o| unsafe { q6_k(r, o) }, |r, o| repack_k::<WIDE_ROWS>(r, BLOCK_Q6_K_BYTES, unpack_q6_k, o)),
    ];
    for (id, bytes, fast, scalar) in cases {
        for (nb, seed) in [(1, 3), (3, 4), (8, 5)] {
            let w = synthetic_blocks(id, WIDE_ROWS * nb, seed).unwrap();
            let rows: Vec<&[u8]> = w.chunks_exact(w.len() / WIDE_ROWS).collect();
            let (mut got, mut want) = (vec![1u8; nb * bytes], vec![2u8; nb * bytes]);
            fast(&rows, &mut got);
            scalar(&rows, &mut want);
            let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
            assert_eq!(wrong, None, "{} blocks={nb}: first differing byte", lookup_type(id).unwrap().name);
        }
    }
}

#[test]
fn a_wide_repack_takes_exactly_sixteen_rows() {
    if !avx512_vnni() {
        return skip_note("AVX-512 VNNI not detected");
    }
    let row = [0u8; BLOCK_Q8_0_BYTES];
    // SAFETY: detected just above.
    assert_refused(|| unsafe { q8_0(&[&row[..]; 15], &mut [0u8; Q8_BYTES]) }, "a wide group is 16 rows");
}
