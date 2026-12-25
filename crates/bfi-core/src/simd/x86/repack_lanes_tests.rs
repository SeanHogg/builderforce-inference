//! Every vector repack against the scalar layout functions, byte for byte.

use super::super::vnni::avx512_vnni;
use super::super::vnni_wide::repack_u8;
use super::super::wide256::plus_one;
use super::super::{available, repack256, repack512};
use super::*;
use crate::simd::prefill_tests::assert_refused;
use crate::simd::repack::{repack_k, repack_q8_0, GROUP_ROWS};
use crate::simd::tests::skip_note;
use crate::simd::wide::WIDE_ROWS;
use bfi_gguf::{lookup_type, q1_0_codes, q8_0_codes, synthetic_blocks, unpack_q4_k, unpack_q5_k, unpack_q6_k, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

type Repack = fn(&[&[u8]], &mut [u8]);

/// The scalar layouts of `R` rows: type, bytes per weight block, repack. `Q8_0` and `Q1_0`
/// as `w + 128`, then the K formats.
fn scalar<const R: usize>() -> [(u32, usize, Repack); 5] {
    [
        (TYPE_Q8_0, q8_bytes(R), |r, o| repack_u8::<R>(r, BLOCK_Q8_0_BYTES, QK8_0, q8_0_codes, o)),
        (TYPE_Q1_0, 4 * q8_bytes(R), |r, o| repack_u8::<R>(r, BLOCK_Q1_0_BYTES, QK1_0, q1_0_codes, o)),
        (TYPE_Q4_K, k_bytes(R), |r, o| repack_k::<R>(r, BLOCK_Q4_K_BYTES, unpack_q4_k, o)),
        (TYPE_Q5_K, k_bytes(R), |r, o| repack_k::<R>(r, BLOCK_Q5_K_BYTES, unpack_q5_k, o)),
        (TYPE_Q6_K, k_bytes(R), |r, o| repack_k::<R>(r, BLOCK_Q6_K_BYTES, unpack_q6_k, o)),
    ]
}

fn assert_same_bytes<const R: usize>((id, bytes, scalar): (u32, usize, Repack), fast: Repack) {
    for (nb, seed) in [(1, 3), (3, 4), (8, 5)] {
        let w = synthetic_blocks(id, R * nb, seed).unwrap();
        let rows: Vec<&[u8]> = w.chunks_exact(w.len() / R).collect();
        let (mut got, mut want) = (vec![1u8; nb * bytes], vec![2u8; nb * bytes]);
        fast(&rows, &mut got);
        scalar(&rows, &mut want);
        let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
        assert_eq!(wrong, None, "{} of {R} rows, blocks={nb}: first differing byte", lookup_type(id).unwrap().name);
    }
}

#[test]
fn every_repack_writes_the_scalar_layouts_bytes() {
    if !avx512_vnni() {
        return skip_note("AVX-512 VNNI not detected");
    }
    // SAFETY (every closure): detected just above.
    let fast: [Repack; 5] = [
        |r, o| unsafe { repack512::q8_0(r, 128, o) },
        |r, o| unsafe { repack512::q1_0(r, 128, o) },
        |r, o| unsafe { repack512::q4_k(r, o) },
        |r, o| unsafe { repack512::q5_k(r, o) },
        |r, o| unsafe { repack512::q6_k(r, o) },
    ];
    scalar::<WIDE_ROWS>().into_iter().zip(fast).for_each(|(s, f)| assert_same_bytes::<WIDE_ROWS>(s, f));
}

#[test]
fn every_256_bit_repack_writes_the_scalar_layouts_bytes() {
    if !available() {
        return skip_note("AVX2+FMA+F16C not detected");
    }
    // SAFETY (every closure): detected just above.
    let fast: [Repack; 5] = [
        |r, o| unsafe { repack256::q8_0(r, 128, o) },
        |r, o| unsafe { repack256::q1_0(r, 128, o) },
        |r, o| unsafe { repack256::q4_k(r, o) },
        |r, o| unsafe { repack256::q5_k(r, o) },
        |r, o| unsafe { repack256::q6_k(r, o) },
    ];
    scalar::<GROUP_ROWS>().into_iter().zip(fast).for_each(|(s, f)| assert_same_bytes::<GROUP_ROWS>(s, f));
    // The AVX2 kernels' forms: `Q8_0` codes as they are, `Q1_0` as `w + 1`.
    assert_same_bytes::<GROUP_ROWS>((TYPE_Q8_0, q8_bytes(GROUP_ROWS), repack_q8_0), |r, o| unsafe { repack256::q8_0(r, 0, o) });
    let w_plus_one: Repack = |r, o| plus_one(r, BLOCK_Q1_0_BYTES, QK1_0, q1_0_codes, o);
    assert_same_bytes::<GROUP_ROWS>((TYPE_Q1_0, 4 * q8_bytes(GROUP_ROWS), w_plus_one), |r, o| unsafe { repack256::q1_0(r, 1, o) });
}

#[test]
fn a_wide_repack_takes_exactly_sixteen_rows() {
    if !avx512_vnni() {
        return skip_note("AVX-512 VNNI not detected");
    }
    let row = [0u8; BLOCK_Q8_0_BYTES];
    // SAFETY: detected just above.
    assert_refused(|| unsafe { repack512::q8_0(&[&row[..]; 15], 128, &mut [0u8; q8_bytes(WIDE_ROWS)]) }, "a wide group is 16 rows");
}
