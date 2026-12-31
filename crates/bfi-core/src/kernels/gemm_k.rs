//! Native GEMM/GEMV over K-quant weights: `y[t, row] = Σ_e W[row, e] · x[t, e]`.
//!
//! On a discrete GPU the loads, not the arithmetic, bound these kernels, so a lane takes
//! whole words: 32 weights of a 256-weight block (16 packed bytes), and the activations
//! four at a time. There is a kernel for a few tokens, and a [staged](gemm_staged_q4_k) one
//! that shares what it loads between many.
//!
//! The first spreads a row over eight lanes, which all work through the row's blocks: with one
//! token, each operation waits for the last, so the length of that walk is what takes the time.
//!
//! Both add the same 16 partial sums per result, in the same order: each is over the blocks, of
//! the 16 elements that half a part holds. So a token's result does not depend on how many are
//! computed with it.
//!
//! The block layouts are ggml's (MIT, Copyright (c) 2023-2026 The ggml authors), see THIRD_PARTY_NOTICES.

use cubecl::prelude::*;

use super::bytes::half_to_f32;

/// Rows per workgroup of the kernels for few tokens.
pub const ROWS: usize = 8;
/// Values per vector.
pub const WIDTH: usize = 4;
/// Most tokens per workgroup of the kernels for few.
pub const MAX_TILE: usize = 8;

/// Tokens per workgroup for `n_tokens`: the smallest power of two that holds them, up to a full tile.
pub fn tile(n_tokens: usize) -> usize {
    n_tokens.next_power_of_two().min(MAX_TILE)
}

/// Rows fold into X·Z as in [`super::gemm_cubes`], tiles go on Y. Returns the count and the row stride.
pub fn cubes(n_out: u32, rows: u32, tiles: u32) -> (CubeCount, u32) {
    super::gemm_cubes(n_out.div_ceil(rows), tiles * super::TOKEN_TILE)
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

/// Adds the products of the first four vectors of `weights` with `x[t, e..]` to `acc[t][0]`, and of the last
/// four with `x[t, e2..]` to `acc[t][1]`, for every token of the tile. `e` and `e2` count vectors.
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
            #[unroll]
            for i in 0..4usize {
                acc[t * 2] += weights[i].dot(x[a + i]);
                acc[t * 2 + 1] += weights[i + 4].dot(x[b + i]);
            }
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
    let lane = usize::cast_from(u);
    #[unroll]
    for t in 0..tokens {
        smem[t * 64usize + lane] = acc[t * 2] + acc[t * 2 + 1];
    }
    sync_cube();
    if u.is_multiple_of(8u32) && row < n_out {
        #[unroll]
        for t in 0..tokens {
            let token = CUBE_POS_Y * tokens as u32 + t as u32;
            if token < n_tokens {
                let mut total = 0.0f32;
                #[unroll]
                for pair in 0..4usize {
                    let a = t * 64usize + lane + pair * 2;
                    total += smem[a] + smem[a + 1];
                }
                y[usize::cast_from(token * n_out + row)] = total;
            }
        }
    }
}

/// The 32 weights of part `part` of `Q4_K` block `block`: nine 4-word vectors, a header and one per part.
/// `weights[..4]` are elements `part / 2 · 64 + part % 2 · 16` on, `weights[4..]` those 32 further.
#[cube]
fn unpack_q4_k<N: Size>(
    w: &Array<Vector<u32, N>>,
    block: u32,
    part: u32,
    weights: &mut Array<Vector<f32, N>>,
) {
    // 32-byte runs hold two groups of 32 weights, in the low and the high nibbles.
    let pair = part / 2u32;
    let shift = (pair % 2u32) * 16u32;
    let shifts = byte_shifts::<N>();
    let at = usize::cast_from(block * 9u32);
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

/// The 32 weights of part `part` of `Q6_K` block `block`: 210 bytes, 128 of low nibbles, 64 of high bit
/// pairs, 16 scales and the block's scale. `weights[..4]` are elements `part / 4 · 128 + part % 4 · 16`
/// on, `weights[4..]` those 64 further.
#[cube]
fn unpack_q6_k<N: Size>(
    w: &Array<u32>,
    block: u32,
    part: u32,
    weights: &mut Array<Vector<f32, N>>,
) {
    // The high bits are pairs `s / 2` and `s / 2 + 2` of 16 other bytes.
    let h = part / 4u32;
    let s = part % 4u32;
    let pair = (s / 2u32) * 2u32;
    let shifts = byte_shifts::<N>();
    let base = block * 105u32;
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
}

/// Rows and tokens per workgroup of the [staged](gemm_staged_q4_k) kernels.
pub const STAGE: usize = 32;

/// The kernels of one format: `$first` is the vector of a block where part `p` starts, `$gap` how many
/// vectors further its second half does.
macro_rules! kernels {
    ($few:ident, $staged:ident, $words:ty, $unpack:ident, |$p:ident| $first:expr, $gap:literal) => {
        /// For few tokens: each lane multiplies the weights it unpacks.
        #[cube(launch_unchecked)]
        #[allow(clippy::too_many_arguments)]
        pub fn $few<N: Size>(
            w: &Array<$words>,
            x: &Array<Vector<f32, N>>,
            y: &mut Array<f32>,
            n_out: u32,
            n_in: u32,
            n_tokens: u32,
            row_stride: u32,
            #[comptime] tokens: usize,
        ) {
            let mut smem = SharedMemory::<f32>::new(tokens * 64usize);
            let mut acc = Array::<f32>::new(tokens * 2usize);
            #[unroll]
            for t in 0..tokens * 2usize {
                acc[t] = 0.0f32;
            }
            let row = (CUBE_POS_Z * row_stride + CUBE_POS_X) * 8u32 + UNIT_POS / 8u32;
            let tok0 = CUBE_POS_Y * tokens as u32;
            if row < n_out && tok0 < n_tokens {
                let stride = n_in / 4u32;
                let blocks = n_in / 256u32;
                let $p = UNIT_POS % 8u32;
                let first = $first;
                let mut weights = Array::<Vector<f32, N>>::new(8usize);
                for k in 0..blocks {
                    $unpack::<N>(w, row * blocks + k, $p, &mut weights);
                    let e = k * 64u32 + first;
                    accumulate::<N>(
                        &mut acc,
                        &weights,
                        x,
                        tok0 * stride,
                        stride,
                        e,
                        e + $gap,
                        n_tokens - tok0,
                        tokens,
                    );
                }
            }
            reduce_and_write(&acc, &mut smem, y, row, n_out, n_tokens, tokens);
        }

        /// For many tokens: a workgroup computes [`STAGE`] rows by [`STAGE`] tokens, 64 elements of the
        /// sums at a time. It first puts those elements' weights and activations in its own memory, a
        /// 64th by each lane, so each is read from the buffers once for all 32 products it is in. Then
        /// four lanes share each 8 rows by 8 tokens, a quarter of the elements each.
        #[cube(launch_unchecked)]
        #[allow(clippy::too_many_arguments)]
        pub fn $staged<N: Size>(
            w: &Array<$words>,
            x: &Array<Vector<f32, N>>,
            y: &mut Array<f32>,
            n_out: u32,
            n_in: u32,
            n_tokens: u32,
            row_stride: u32,
        ) {
            // Weights, then activations from 512 on: [row or token][16 vectors of elements]. After
            // a walk over the blocks, the sums: [lane][16 vectors].
            let mut shared = SharedMemory::<Vector<f32, N>>::new(1024usize);
            let mut weights = Array::<Vector<f32, N>>::new(8usize);
            let mut acc = Array::<f32>::new(64usize);
            // The tile's results that the lane adds up and writes: two tokens by eight rows.
            let mut totals = Array::<Vector<f32, N>>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                totals[i] = Vector::<f32, N>::new(0.0f32);
            }
            let u = UNIT_POS;
            let row0 = (CUBE_POS_Z * row_stride + CUBE_POS_X) * 32u32;
            let tok0 = CUBE_POS_Y * 32u32;
            // What the lane stages: half of the 64 elements, of one row and of one token.
            let line = u / 2u32;
            let odd = u % 2u32;
            let slot = usize::cast_from(line * 16u32 + odd * 4u32);
            let stride = n_in / 4u32;
            let blocks = n_in / 256u32;
            // What it multiplies: a quarter of the elements, of 8 rows by 8 tokens.
            let part = u % 4u32;
            let my_rows = usize::cast_from((u / 16u32) * 128u32 + part * 4u32);
            let my_tokens = usize::cast_from(512u32 + (u / 4u32 % 4u32) * 128u32 + part * 4u32);
            let tile = usize::cast_from((u - part) * 16u32);
            for pair in 0..4u32 {
                let $p = pair * 2u32 + odd;
                let first = $first;
                #[unroll]
                for i in 0..64usize {
                    acc[i] = 0.0f32;
                }
                for k in 0..blocks {
                    if row0 + line < n_out {
                        $unpack::<N>(w, (row0 + line) * blocks + k, $p, &mut weights);
                        #[unroll]
                        for i in 0..4usize {
                            shared[slot + i] = weights[i];
                            shared[slot + 8 + i] = weights[i + 4];
                        }
                    }
                    if tok0 + line < n_tokens {
                        let at = usize::cast_from((tok0 + line) * stride + k * 64u32 + first);
                        let far = at + usize::cast_from($gap);
                        #[unroll]
                        for i in 0..4usize {
                            shared[512 + slot + i] = x[at + i];
                            shared[512 + slot + 8 + i] = x[far + i];
                        }
                    }
                    sync_cube();
                    #[unroll]
                    for v in 0..4usize {
                        let mut wv = Array::<Vector<f32, N>>::new(8usize);
                        #[unroll]
                        for r in 0..8usize {
                            wv[r] = shared[my_rows + r * 16 + v];
                        }
                        #[unroll]
                        for t in 0..8usize {
                            let xv = shared[my_tokens + t * 16 + v];
                            #[unroll]
                            for r in 0..8usize {
                                acc[t * 8 + r] += wv[r].dot(xv);
                            }
                        }
                    }
                    sync_cube();
                }
                #[unroll]
                for i in 0..16usize {
                    let mut sums = Vector::<f32, N>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        sums[j] = acc[i * 4 + j];
                    }
                    shared[usize::cast_from(u) * 16 + i] = sums;
                }
                sync_cube();
                #[unroll]
                for i in 0..4usize {
                    let a = tile + usize::cast_from(part * 4u32) + i;
                    // The halves of a part first, as a lane of the kernel for few tokens does.
                    totals[i] += (shared[a] + shared[a + 32]) + (shared[a + 16] + shared[a + 48]);
                }
                sync_cube();
            }
            #[unroll]
            for i in 0..4usize {
                let token = tok0 + (u / 4u32 % 4u32) * 8u32 + part * 2u32 + i as u32 / 2u32;
                #[unroll]
                for j in 0..4usize {
                    let row = row0 + (u / 16u32) * 8u32 + (i as u32 % 2u32) * 4u32 + j as u32;
                    if token < n_tokens && row < n_out {
                        y[usize::cast_from(token * n_out + row)] = totals[i][j];
                    }
                }
            }
        }
    };
}

kernels!(gemm_q4_k, gemm_staged_q4_k, Vector<u32, N>, unpack_q4_k, |p| p / 2u32 * 16u32 + p % 2u32 * 4u32, 8u32);
kernels!(
    gemm_q6_k,
    gemm_staged_q6_k,
    u32,
    unpack_q6_k,
    |p| p / 4u32 * 32u32 + p % 4u32 * 4u32,
    16u32
);
