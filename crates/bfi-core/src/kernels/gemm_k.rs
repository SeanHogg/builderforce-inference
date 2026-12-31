//! Native GEMM/GEMV over K-quant weights: `y[t, row] = Σ_e W[row, e] · x[t, e]`.
//!
//! On a discrete GPU the loads, not the arithmetic, bound these kernels, so a lane takes
//! whole words: 32 weights of a 256-weight block (16 packed bytes), and the activations
//! four at a time. A workgroup computes [`ROWS`] rows: lane `u` takes part `u % 8` of every
//! block of row `u / 8`, which keeps all 64 lanes busy at any row width. The weights a lane
//! unpacks are used for every token of its tile.
//!
//! One token and a tile of them run the same loop over the same sums, so a token's result
//! does not depend on how many are computed with it.
//!
//! The block layouts are ggml's (MIT, Copyright (c) 2023-2026 The ggml authors), see THIRD_PARTY_NOTICES.

use cubecl::prelude::*;

use super::bytes::half_to_f32;

/// Rows per workgroup.
pub const ROWS: u32 = 8;
/// Values per vector.
pub const WIDTH: usize = 4;
/// Most tokens per workgroup.
pub const MAX_TILE: usize = 8;

/// Tokens per workgroup for `n_tokens`: the smallest power of two that holds them, up to a full tile.
pub fn tile(n_tokens: usize) -> usize {
    n_tokens.next_power_of_two().min(MAX_TILE)
}

/// Rows fold into X·Z as in [`super::gemm_cubes`], tiles go on Y. Returns the count and the row stride.
pub fn cubes(n_out: u32, tiles: u32) -> (CubeCount, u32) {
    super::gemm_cubes(n_out.div_ceil(ROWS), tiles * super::TOKEN_TILE)
}

/// Bit offsets of a word's four bytes.
#[cube]
fn byte_shifts<N: Size>() -> Vector<u32, N> {
    let mut shifts = Vector::<u32, N>::empty();
    #[unroll]
    for i in 0..4usize {
        shifts[i] = i as u32 * 8u32;
    }
    shifts
}

/// `acc[t] += Σ weights · x[t, e..e + 16] + Σ weights' · x[t, e2..e2 + 16]`: the first four vectors
/// of `weights`, then the last four, for every token of the tile. `e` and `e2` count vectors.
#[cube]
fn accumulate<N: Size>(
    acc: &mut Array<f32>,
    weights: &Array<Vector<f32, N>>,
    x: &Array<Vector<f32, N>>,
    xb: u32,
    stride: u32,
    e: u32,
    e2: u32,
    n: u32,
    #[comptime] tokens: usize,
) {
    #[unroll]
    for t in 0..tokens {
        if (t as u32) < n {
            let at = xb + t as u32 * stride;
            let a = usize::cast_from(at + e);
            let b = usize::cast_from(at + e2);
            let mut sum = Vector::<f32, N>::new(0.0f32);
            #[unroll]
            for i in 0..4usize {
                sum += weights[i] * x[a + i];
                sum += weights[i + 4] * x[b + i];
            }
            acc[t] += sum[0] + sum[1] + sum[2] + sum[3];
        }
    }
}

/// Sum each row's eight lanes and write the tile.
#[cube]
fn reduce_and_write(
    acc: &Array<f32>,
    smem: &mut SharedMemory<f32>,
    y: &mut Array<f32>,
    row: u32,
    n_out: u32,
    n_tokens: u32,
    #[comptime] tokens: usize,
) {
    let u = UNIT_POS;
    #[unroll]
    for t in 0..tokens {
        smem[t * 64usize + usize::cast_from(u)] = acc[t];
    }
    sync_cube();
    if u.is_multiple_of(8u32) && row < n_out {
        #[unroll]
        for t in 0..tokens {
            let token = CUBE_POS_Y * tokens as u32 + t as u32;
            if token < n_tokens {
                let base = t * 64usize + usize::cast_from(u);
                let mut sum = 0.0f32;
                #[unroll]
                for i in 0..8usize {
                    sum += smem[base + i];
                }
                y[usize::cast_from(token * n_out + row)] = sum;
            }
        }
    }
}

/// `Q4_K`: 144-byte blocks, nine 4-word vectors: a header and one vector per lane.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_k<N: Size>(
    w: &Array<Vector<u32, N>>,
    x: &Array<Vector<f32, N>>,
    y: &mut Array<f32>,
    n_out: u32,
    n_in: u32,
    n_tokens: u32,
    row_stride: u32,
    #[comptime] tokens: usize,
) {
    let mut smem = SharedMemory::<f32>::new(tokens * 64usize);
    let mut acc = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        acc[t] = 0.0f32;
    }
    let row = (CUBE_POS_Z * row_stride + CUBE_POS_X) * 8u32 + UNIT_POS / 8u32;
    let tok0 = CUBE_POS_Y * tokens as u32;
    if row < n_out && tok0 < n_tokens {
        let stride = n_in / 4u32;
        let blocks = n_in / 256u32;
        let part = UNIT_POS % 8u32;
        // 32-byte runs hold two groups of 32 weights, in the low and the high nibbles.
        let pair = part / 2u32;
        let odd = part % 2u32;
        let shift = (pair % 2u32) * 16u32;
        let shifts = byte_shifts::<N>();
        let mut weights = Array::<Vector<f32, N>>::new(8usize);
        for k in 0..blocks {
            let at = usize::cast_from((row * blocks + k) * 9u32);
            let head = w[at];
            let d = half_to_f32(head[0] & 65535u32);
            let m = half_to_f32(head[0] >> 16u32);
            // Scale and minimum of the pair's two groups. The first four groups use the low six
            // bits. The last four join the top two with a nibble.
            let a = head[1] >> shift;
            let b = head[2] >> shift;
            let c = head[3] >> shift;
            let mut s0 = a & 63u32;
            let mut s1 = (a >> 8u32) & 63u32;
            let mut m0 = b & 63u32;
            let mut m1 = (b >> 8u32) & 63u32;
            if pair >= 2u32 {
                s0 = (c & 15u32) | ((a >> 2u32) & 48u32);
                s1 = ((c >> 8u32) & 15u32) | ((a >> 10u32) & 48u32);
                m0 = ((c >> 4u32) & 15u32) | ((b >> 2u32) & 48u32);
                m1 = ((c >> 12u32) & 15u32) | ((b >> 10u32) & 48u32);
            }
            let s0 = Vector::<f32, N>::new(d * f32::cast_from(s0));
            let s1 = Vector::<f32, N>::new(d * f32::cast_from(s1));
            let m0 = Vector::<f32, N>::new(m * f32::cast_from(m0));
            let m1 = Vector::<f32, N>::new(m * f32::cast_from(m1));
            let q = w[at + 1 + usize::cast_from(part)];
            #[unroll]
            for i in 0..4usize {
                let bytes = Vector::<u32, N>::new(q[i]) >> shifts;
                let low = bytes & Vector::new(15u32);
                let high = (bytes >> Vector::new(4u32)) & Vector::new(15u32);
                weights[i] = s0 * Vector::cast_from(low) - m0;
                weights[i + 4] = s1 * Vector::cast_from(high) - m1;
            }
            let e = k * 64u32 + pair * 16u32 + odd * 4u32;
            accumulate::<N>(&mut acc, &weights, x, tok0 * stride, stride, e, e + 8u32, n_tokens - tok0, tokens);
        }
    }
    reduce_and_write(&acc, &mut smem, y, row, n_out, n_tokens, tokens);
}

/// The word at half-word `half` of `w`: every other 210-byte `Q6_K` block starts in the middle of one.
#[cube]
fn word_at_half(w: &Array<u32>, half: u32) -> u32 {
    let i = usize::cast_from(half / 2u32);
    let mut word = w[i];
    if half % 2u32 == 1u32 {
        word = (word >> 16u32) | (w[i + 1] << 16u32);
    }
    word
}

/// `Q6_K`: 210-byte blocks: 128 bytes of low nibbles, 64 of high bit pairs, 16 scales, the block's scale.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q6_k<N: Size>(
    w: &Array<u32>,
    x: &Array<Vector<f32, N>>,
    y: &mut Array<f32>,
    n_out: u32,
    n_in: u32,
    n_tokens: u32,
    row_stride: u32,
    #[comptime] tokens: usize,
) {
    let mut smem = SharedMemory::<f32>::new(tokens * 64usize);
    let mut acc = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        acc[t] = 0.0f32;
    }
    let row = (CUBE_POS_Z * row_stride + CUBE_POS_X) * 8u32 + UNIT_POS / 8u32;
    let tok0 = CUBE_POS_Y * tokens as u32;
    if row < n_out && tok0 < n_tokens {
        let stride = n_in / 4u32;
        let blocks = n_in / 256u32;
        let part = UNIT_POS % 8u32;
        // Half `h` of the block is 128 weights: 16 at `s · 16` in the low nibbles, 16 more 64 on
        // in the high ones. Their high bits are pairs `s / 2` and `s / 2 + 2` of 16 other bytes.
        let h = part / 4u32;
        let s = part % 4u32;
        let pair = (s / 2u32) * 2u32;
        let shifts = byte_shifts::<N>();
        let mut weights = Array::<Vector<f32, N>>::new(8usize);
        for k in 0..blocks {
            let base = (row * blocks + k) * 105u32;
            let scales = word_at_half(w, base + 96u32 + h * 4u32) >> (s * 8u32);
            let scales2 = word_at_half(w, base + 98u32 + h * 4u32) >> (s * 8u32);
            let dw = w[usize::cast_from((base + 104u32) / 2u32)];
            let d = half_to_f32((dw >> (((base + 104u32) % 2u32) * 16u32)) & 65535u32);
            let s0 = Vector::<f32, N>::new(d * (f32::cast_from((scales & 255u32) ^ 128u32) - 128.0f32));
            let s1 = Vector::<f32, N>::new(d * (f32::cast_from((scales2 & 255u32) ^ 128u32) - 128.0f32));
            let ql = base + h * 32u32 + s * 8u32;
            let qh = base + 64u32 + h * 16u32 + (s % 2u32) * 8u32;
            #[unroll]
            for i in 0..4usize {
                let at = i as u32 * 2u32;
                let lo = Vector::<u32, N>::new(word_at_half(w, ql + at)) >> shifts;
                let hi = Vector::<u32, N>::new(word_at_half(w, qh + at) >> pair) >> shifts;
                let q0 = (lo & Vector::new(15u32)) | ((hi & Vector::new(3u32)) << Vector::new(4u32));
                let q1 = ((lo >> Vector::new(4u32)) & Vector::new(15u32)) | (hi & Vector::new(48u32));
                weights[i] = s0 * (Vector::cast_from(q0) - Vector::new(32.0f32));
                weights[i + 4] = s1 * (Vector::cast_from(q1) - Vector::new(32.0f32));
            }
            let e = k * 64u32 + h * 32u32 + s * 4u32;
            accumulate::<N>(&mut acc, &weights, x, tok0 * stride, stride, e, e + 16u32, n_tokens - tok0, tokens);
        }
    }
    reduce_and_write(&acc, &mut smem, y, row, n_out, n_tokens, tokens);
}
