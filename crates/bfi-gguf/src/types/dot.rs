//! The shared bodies of the per-format row kernels: "dequantize the block's codes"
//! (every [`CodesFn`] format) and "dequantize into scratch, then dot" (every format
//! without a fused dot). Generic over the block size and the decoder, so each format's
//! `dequant_row` / `vec_dot` monomorphizes to the loop it had inline — no dispatch, no
//! allocation.

/// `out[i] = codes[i] · d` for an `N`-weight block decoded by `codes` (a
/// [`CodesFn`](super::CodesFn)).
#[inline(always)]
pub(super) fn dequant_codes<const N: usize>(
    block: &[u8],
    out: &mut [f32],
    codes: impl Fn(&[u8], &mut [i8]) -> f32,
) {
    let mut buf = [0i8; N];
    let d = codes(block, &mut buf);
    for (o, &c) in out.iter_mut().zip(&buf) {
        *o = c as f32 * d;
    }
}

/// `Σ w[i]·y[i]` for an `N`-weight block, `w` dequantized by `dequant` into stack
/// scratch, summed in weight order.
#[inline(always)]
pub(super) fn vec_dot_dequant<const N: usize>(
    block: &[u8],
    y: &[f32],
    dequant: impl Fn(&[u8], &mut [f32]),
) -> f32 {
    let mut tmp = [0.0f32; N];
    dequant(block, &mut tmp);
    tmp.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use crate::types::synthetic::{synthetic_blocks, synthetic_floats};
    use crate::types::{
        dequant_q4_0, dequant_q8_0, dequantize_row_pq2_0, dequantize_row_ptq1_0,
        dequantize_row_q1_0, lookup_type, pq2_0_codes, ptq1_0_codes, q1_0_codes, q8_0_codes,
        vec_dot_pq2_0, vec_dot_ptq1_0, vec_dot_q4_0, vec_dot_q8_0, CodesFn, TYPE_PQ2_0,
        TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_0, TYPE_Q8_0,
    };

    type Dequant = fn(&[u8], &mut [f32]);
    type Dot = fn(&[u8], &[f32]) -> f32;

    /// The pre-consolidation `vec_dot_*` body, verbatim: dequantize into scratch, dot.
    fn old_vec_dot(block: &[u8], y: &[f32], elems: usize, dequant: Dequant) -> f32 {
        let mut tmp = vec![0.0f32; elems];
        dequant(block, &mut tmp);
        tmp.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
    }

    /// The pre-consolidation code-format `dequant_row` body, verbatim.
    fn old_dequant_codes(block: &[u8], out: &mut [f32], elems: usize, codes: CodesFn) {
        let mut buf = vec![0i8; elems];
        let d = codes(block, &mut buf);
        for (o, &c) in out.iter_mut().zip(&buf) {
            *o = c as f32 * d;
        }
    }

    #[test]
    fn regression_shared_vec_dot_matches_each_old_per_type_dot_bit_for_bit() {
        let cases: [(u32, Dequant, Dot); 4] = [
            (TYPE_Q4_0, dequant_q4_0, vec_dot_q4_0),
            (TYPE_Q8_0, dequant_q8_0, vec_dot_q8_0),
            (TYPE_PQ2_0, dequantize_row_pq2_0, vec_dot_pq2_0),
            (TYPE_PTQ1_0, dequantize_row_ptq1_0, vec_dot_ptq1_0),
        ];
        for (id, dequant, dot) in cases {
            let ty = lookup_type(id).unwrap();
            for seed in 1..=8 {
                let blocks = synthetic_blocks(id, 3, seed).unwrap();
                let y = synthetic_floats(ty.block_elems, seed + 50);
                for blk in blocks.chunks_exact(ty.block_bytes) {
                    let want = old_vec_dot(blk, &y, ty.block_elems, dequant);
                    assert_eq!(dot(blk, &y).to_bits(), want.to_bits(), "{} seed {seed}", ty.name);
                }
            }
        }
    }

    #[test]
    fn regression_shared_dequant_codes_matches_each_old_per_type_dequant_bit_for_bit() {
        let cases: [(u32, CodesFn, Dequant); 4] = [
            (TYPE_Q8_0, q8_0_codes, dequant_q8_0),
            (TYPE_Q1_0, q1_0_codes, dequantize_row_q1_0),
            (TYPE_PQ2_0, pq2_0_codes, dequantize_row_pq2_0),
            (TYPE_PTQ1_0, ptq1_0_codes, dequantize_row_ptq1_0),
        ];
        for (id, codes, dequant) in cases {
            let ty = lookup_type(id).unwrap();
            let blocks = synthetic_blocks(id, 4, 7).unwrap();
            for blk in blocks.chunks_exact(ty.block_bytes) {
                let mut want = vec![0.0f32; ty.block_elems];
                old_dequant_codes(blk, &mut want, ty.block_elems, codes);
                let mut got = vec![0.0f32; ty.block_elems];
                dequant(blk, &mut got);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{}", ty.name);
            }
        }
    }
}
