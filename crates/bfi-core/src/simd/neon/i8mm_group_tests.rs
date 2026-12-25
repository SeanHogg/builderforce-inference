//! `q8_group_mm` against the `vmull` q8 group kernel over the step layout, bit for bit.

use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q8_0};

use super::super::group::q8_group;
use super::super::idot::Mull;
use super::*;
use crate::simd::act::ActBlock;
use crate::simd::repack::{
    repack_pq2_0, repack_pq2_0_mm, repack_ptq1_0, repack_ptq1_0_mm, repack_q1_0, repack_q1_0_mm, repack_q8_0,
    repack_q8_0_mm, RepackFn, GROUP_ELEMS,
};

/// `T` tokens of the step kernel, the mm kernel, for every width.
fn both<const T: usize>(step: &[u8], mm: &[u8], xs: &[BlockQ8_0], stride: usize) -> (Vec<[f32; GROUP_ROWS]>, Vec<[f32; GROUP_ROWS]>) {
    let (mut a, mut b) = (vec![[0.0f32; GROUP_ROWS]; T], vec![[0.0f32; GROUP_ROWS]; T]);
    // SAFETY: `vmull` is baseline NEON; the caller checked `i8mm`.
    unsafe {
        q8_group::<Mull, T>(step, xs, stride, &mut a);
        q8_group_mm::<T>(mm, xs, stride, &mut b);
    }
    (a, b)
}

#[test]
fn regression_the_smmla_group_equals_the_step_group_bit_for_bit() {
    // regression: a new prefill group kernel (two tokens per `smmla`) must give each
    // (row, token) the bits of the sdot / vmull group kernel, so prefill stays equal to
    // the tiles and to decode.
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        eprintln!("skipped: this CPU has no i8mm");
        return;
    }
    let formats: [(u32, RepackFn, RepackFn); 4] = [
        (TYPE_Q8_0, repack_q8_0, repack_q8_0_mm),
        (TYPE_Q1_0, repack_q1_0, repack_q1_0_mm),
        (TYPE_PQ2_0, repack_pq2_0, repack_pq2_0_mm),
        (TYPE_PTQ1_0, repack_ptq1_0, repack_ptq1_0_mm),
    ];
    for (id, step_fn, mm_fn) in formats {
        let ty = lookup_type(id).unwrap();
        let nb = 2;
        let n_in = nb * ty.block_elems;
        let w = synthetic_blocks(id, GROUP_ROWS * nb, 5).unwrap();
        let rows: Vec<&[u8]> = w.chunks_exact(nb * ty.block_bytes).collect();
        let len = n_in / GROUP_ELEMS * GROUP_BLOCK_BYTES;
        let (mut step, mut mm) = (vec![0u8; len], vec![0u8; len]);
        step_fn(&rows, &mut step);
        mm_fn(&rows, &mut mm);
        let stride = n_in / GROUP_ELEMS;
        let x = synthetic_floats(8 * n_in, 6);
        let xs: Vec<BlockQ8_0> = x.chunks_exact(GROUP_ELEMS).map(BlockQ8_0::quantize).collect();
        let check = |(a, b): (Vec<[f32; GROUP_ROWS]>, Vec<[f32; GROUP_ROWS]>), t: usize| {
            for (ra, rb) in a.iter().zip(&b) {
                for (va, vb) in ra.iter().zip(rb) {
                    assert_eq!(va.to_bits(), vb.to_bits(), "type {id}, {t} tokens");
                }
            }
        };
        check(both::<1>(&step, &mm, &xs, stride), 1);
        check(both::<2>(&step, &mm, &xs, stride), 2);
        check(both::<3>(&step, &mm, &xs, stride), 3);
        check(both::<4>(&step, &mm, &xs, stride), 4);
        check(both::<5>(&step, &mm, &xs, stride), 5);
        check(both::<8>(&step, &mm, &xs, stride), 8);
    }
}
