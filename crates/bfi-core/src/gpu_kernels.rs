//! CubeCL fused GEMV kernels for PQ2_0 / PTQ1_0 (M1) and the host launcher
//! for Q1_0, whose `#[cube]` kernel lives in [`crate::kernels::gemm`] so the
//! native backend and the WebGPU resident path share one implementation.
//!
//! Compiled only when a GPU feature (`cuda`/`rocm`/`vulkan`/`metal`) is on.

use cubecl::prelude::*;

use bfi_gguf::{f32s_from_le, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0};
use crate::row_gemv;
use crate::kernels::{gemm::gemm_q1_0, gemm_cubes, lanes};

#[cube(launch_unchecked)]
fn gemv_pq2(
    qs: &Array<u32>,
    scales: &Array<f32>,
    x: &Array<f32>,
    out: &mut Array<f32>,
    n_out: u32,
    n_blocks: u32,
) {
    // CubeCL 0.10: ABSOLUTE_POS and Array indices are usize.
    let n_out_us = usize::cast_from(n_out);
    let n_blocks_us = usize::cast_from(n_blocks);
    if ABSOLUTE_POS < n_out_us {
        let row = ABSOLUTE_POS;
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let b_us = usize::cast_from(b);
            let d = scales[row * n_blocks_us + b_us];
            let qs_base = (row * n_blocks_us + b_us) * 8;
            let x_base = b_us * 128;
            for j in 0..128u32 {
                let j_us = usize::cast_from(j);
                let word = qs[qs_base + j_us / 16];
                let shift = (j % 16) * 2;
                let q = (word >> shift) & 3;
                let w = (f32::cast_from(q) - 1.0) * d;
                acc += w * x[x_base + j_us];
            }
        }
        out[row] = acc;
    }
}

#[cube]
fn pow3_of(n: u32) -> u32 {
    let mut p = 1u32;
    for _ in 0..n {
        p *= 3u32;
    }
    p
}

#[cube]
fn trit_of(byte: u32, n: u32) -> u32 {
    let wrapped = (byte * pow3_of(n)) & 255;
    (wrapped * 3) >> 8
}

#[cube(launch_unchecked)]
fn gemv_ptq1(
    qs: &Array<u32>,
    qh: &Array<u32>,
    scales: &Array<f32>,
    x: &Array<f32>,
    out: &mut Array<f32>,
    n_out: u32,
    n_blocks: u32,
) {
    let n_out_us = usize::cast_from(n_out);
    let n_blocks_us = usize::cast_from(n_blocks);
    if ABSOLUTE_POS < n_out_us {
        let row = ABSOLUTE_POS;
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let b_us = usize::cast_from(b);
            let d = scales[row * n_blocks_us + b_us];
            let qs_base = (row * n_blocks_us + b_us) * 6;
            let x_base = b_us * 128;
            let mut i = 0;
            for n in 0..5u32 {
                for m in 0..16u32 {
                    let m_us = usize::cast_from(m);
                    let word = qs[qs_base + m_us / 4];
                    let byte = (word >> ((m % 4) * 8)) & 255;
                    let w = (f32::cast_from(trit_of(byte, n)) - 1.0) * d;
                    acc += w * x[x_base + i];
                    i += 1;
                }
            }
            for n in 0..5u32 {
                for m in 0..8u32 {
                    let m_us = usize::cast_from(m);
                    let word = qs[qs_base + 4 + m_us / 4];
                    let byte = (word >> ((m % 4) * 8)) & 255;
                    let w = (f32::cast_from(trit_of(byte, n)) - 1.0) * d;
                    acc += w * x[x_base + i];
                    i += 1;
                }
            }
            let qh_word = qh[row * n_blocks_us + b_us];
            for n in 0..4u32 {
                for h in 0..2u32 {
                    let byte = (qh_word >> (h * 8)) & 255;
                    let w = (f32::cast_from(trit_of(byte, n)) - 1.0) * d;
                    acc += w * x[x_base + i];
                    i += 1;
                }
            }
        }
        out[row] = acc;
    }
}

/// Device-buffer bytes of a host slice of f32 / u32 words (native byte order, as the
/// device reads them).
fn as_bytes<T: bfi_gguf::LeWord>(v: &[T]) -> &[u8] {
    // SAFETY: every caller here passes f32 or u32 slices (4-byte plain data, no padding).
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, core::mem::size_of_val(v)) }
}

/// The first `n` f32s of a read-back device buffer.
fn first_f32s(bytes: &[u8], n: usize) -> Vec<f32> {
    f32s_from_le(bytes)[..n].to_vec()
}

/// Upload each host slice, launch the one-lane-per-row GEMV `$kernel` over `$n_out`
/// rows (64 per cube) with `($n_out, $n_blocks)`, and read the `$n_out` results back.
macro_rules! launch_row_gemv {
    ($kernel:ident, $client:expr, $n_out:expr, $n_blocks:expr; $($buf:ident),+) => {{
        let client = $client;
        let n = $n_out as usize;
        $(let $buf = (client.create_from_slice(as_bytes(&$buf[..])), $buf.len());)+
        let out_h = client.empty(n * 4);
        let cube_dim = 64u32;
        unsafe {
            $kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static($n_out.div_ceil(cube_dim).max(1), 1, 1),
                CubeDim::new_1d(cube_dim),
                $(ArrayArg::from_raw_parts($buf.0, $buf.1),)+
                ArrayArg::from_raw_parts(out_h.clone(), n),
                $n_out,
                $n_blocks,
            );
        }
        first_f32s(&client.read_one_unchecked(out_h), n)
    }};
}

/// Raw GGUF bytes padded to whole `u32` words (kernels read words, unpack bytes).
pub fn padded_words(bytes: &[u8]) -> Vec<u8> {
    let mut v = bytes.to_vec();
    v.resize(bytes.len().div_ceil(4) * 4, 0);
    v
}

/// Q1_0 GEMV: weights uploaded exactly as packed (18 B / 128 weights).
pub fn launch_gemv_q1<R: Runtime>(
    client: &ComputeClient<R>,
    weights: &[u8],
    x: &[f32],
    n_out: u32,
    n_in: u32,
) -> Vec<f32> {
    let words = padded_words(weights);
    let n_words = words.len() / 4;
    let w_h = client.create_from_slice(&words);
    let x_h = client.create_from_slice(as_bytes(x));
    let n = n_out as usize;
    let out_h = client.empty(n * 4);
    let (count, row_stride) = gemm_cubes(n_out, 1);
    unsafe {
        gemm_q1_0::launch_unchecked::<R>(
            client,
            count,
            lanes(),
            ArrayArg::from_raw_parts(w_h, n_words),
            ArrayArg::from_raw_parts(x_h, x.len()),
            ArrayArg::from_raw_parts(out_h.clone(), n),
            n_out,
            n_in,
            1u32,
            row_stride,
        );
    }
    first_f32s(&client.read_one_unchecked(out_h), n)
}

/// `launch()`, or the CPU row GEMV (`row_gemv`) of the same `ggml_type` weights if the
/// launch panics (missing compiler feature, device reset).
fn launched_or_cpu(
    ggml_type: u32,
    weights: &[u8],
    x: &[f32],
    n_out: usize,
    n_in: usize,
    launch: impl FnOnce() -> Vec<f32>,
) -> anyhow::Result<Vec<f32>> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(launch)) {
        Ok(y) => Ok(y),
        Err(_) => row_gemv(ggml_type, weights, x, n_out, n_in),
    }
}

/// The fused GEMV of a `Q1_0`, `PQ2_0` or `PTQ1_0` weight on the device (the
/// sub-byte formats get host packing first), with the CPU fallback of [`launched_or_cpu`].
/// Any other `ggml_type` runs the CPU row GEMV.
pub fn fused_gemv_or_cpu<R: Runtime>(
    client: &ComputeClient<R>,
    ggml_type: u32,
    weights: &[u8],
    x: &[f32],
    n_out: usize,
    n_in: usize,
) -> anyhow::Result<Vec<f32>> {
    let (rows, n_blocks) = (n_out as u32, (n_in / 128) as u32);
    match ggml_type {
        TYPE_Q1_0 => {
            if !n_in.is_multiple_of(128) || weights.len() != n_out * (n_in / 128) * 18 {
                anyhow::bail!("q1_0 gemv: bytes {} do not match {n_out}x{n_in}", weights.len());
            }
            launched_or_cpu(ggml_type, weights, x, n_out, n_in, || {
                launch_gemv_q1::<R>(client, weights, x, rows, n_in as u32)
            })
        }
        TYPE_PQ2_0 => {
            let (qs, scales) = pack_pq2(weights, n_out, n_in)?;
            launched_or_cpu(ggml_type, weights, x, n_out, n_in, || {
                launch_row_gemv!(gemv_pq2, client, rows, n_blocks; qs, scales, x)
            })
        }
        TYPE_PTQ1_0 => {
            let (qs, qh, scales) = pack_ptq1(weights, n_out, n_in)?;
            launched_or_cpu(ggml_type, weights, x, n_out, n_in, || {
                launch_row_gemv!(gemv_ptq1, client, rows, n_blocks; qs, qh, scales, x)
            })
        }
        _ => row_gemv(ggml_type, weights, x, n_out, n_in),
    }
}

/// The number of 128-weight blocks in `bytes`, checked to be exactly `n_out` rows of
/// `n_in` weights at `block_bytes` per block (`what` names the format in the error).
fn checked_blocks(bytes: &[u8], n_out: usize, n_in: usize, block_bytes: usize, what: &str) -> anyhow::Result<usize> {
    if !n_in.is_multiple_of(128) {
        anyhow::bail!("{what} pack: n_in {n_in} % 128 != 0");
    }
    let n_blocks = n_in / 128;
    let row_bytes = n_blocks * block_bytes;
    if bytes.len() != n_out * row_bytes {
        anyhow::bail!("{what} pack: bytes {} != {n_out}*{row_bytes}", bytes.len());
    }
    Ok(n_out * n_blocks)
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le_f16(b: &[u8]) -> f32 {
    bfi_gguf::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// PQ2_0 blocks (`f16 d`, 32 code bytes) → 8 code words and one f32 scale per block.
pub fn pack_pq2(bytes: &[u8], n_out: usize, n_in: usize) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    let total = checked_blocks(bytes, n_out, n_in, 34, "pq2")?;
    let mut qs = Vec::with_capacity(total * 8);
    let mut scales = Vec::with_capacity(total);
    for blk in bytes.as_chunks::<34>().0 {
        scales.push(le_f16(&blk[0..2]));
        qs.extend(blk[2..34].as_chunks::<4>().0.iter().map(|b| le_u32(b)));
    }
    Ok((qs, scales))
}

/// PTQ1_0 blocks (24 `qs` bytes, 2 `qh` bytes, `f16 d`) → 6 `qs` words, one `qh`
/// word and one f32 scale per block.
pub fn pack_ptq1(bytes: &[u8], n_out: usize, n_in: usize) -> anyhow::Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
    let total = checked_blocks(bytes, n_out, n_in, 28, "ptq1")?;
    let mut qs = Vec::with_capacity(total * 6);
    let mut qh = Vec::with_capacity(total);
    let mut scales = Vec::with_capacity(total);
    for blk in bytes.as_chunks::<28>().0 {
        qs.extend(blk[0..24].as_chunks::<4>().0.iter().map(|b| le_u32(b)));
        qh.push(u32::from_le_bytes([blk[24], blk[25], 0, 0]));
        scales.push(le_f16(&blk[26..28]));
    }
    Ok((qs, qh, scales))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed)).collect()
    }

    #[test]
    fn regression_pack_pq2_keeps_the_row_block_word_order() {
        let (n_out, n_in) = (3, 256);
        let w = bytes(n_out * 2 * 34, 5);
        let (qs, scales) = pack_pq2(&w, n_out, n_in).unwrap();
        assert_eq!((qs.len(), scales.len()), (3 * 2 * 8, 3 * 2));
        for blk in 0..n_out * 2 {
            let off = blk * 34;
            assert_eq!(scales[blk].to_bits(), le_f16(&w[off..off + 2]).to_bits());
            for k in 0..8 {
                assert_eq!(qs[blk * 8 + k], le_u32(&w[off + 2 + k * 4..]));
            }
        }
        assert!(pack_pq2(&w, n_out, 100).unwrap_err().to_string().contains("pq2 pack: n_in 100 % 128 != 0"));
        assert!(pack_pq2(&w[1..], n_out, n_in).unwrap_err().to_string().contains("pq2 pack: bytes 203 != 3*68"));
    }

    #[test]
    fn regression_pack_ptq1_keeps_the_row_block_word_order() {
        let (n_out, n_in) = (2, 384);
        let w = bytes(n_out * 3 * 28, 11);
        let (qs, qh, scales) = pack_ptq1(&w, n_out, n_in).unwrap();
        assert_eq!((qs.len(), qh.len(), scales.len()), (2 * 3 * 6, 6, 6));
        for blk in 0..n_out * 3 {
            let off = blk * 28;
            for k in 0..6 {
                assert_eq!(qs[blk * 6 + k], le_u32(&w[off + k * 4..]));
            }
            assert_eq!(qh[blk], w[off + 24] as u32 | (w[off + 25] as u32) << 8);
            assert_eq!(scales[blk].to_bits(), le_f16(&w[off + 26..off + 28]).to_bits());
        }
        assert!(pack_ptq1(&w[..10], n_out, n_in).unwrap_err().to_string().contains("ptq1 pack: bytes 10 != 2*84"));
    }

    #[test]
    fn regression_first_f32s_truncates_the_readback() {
        let b = bfi_gguf::le_bytes_of(&[1.0f32, 2.0, 3.0]);
        assert_eq!(first_f32s(&b, 2), vec![1.0, 2.0]);
    }
}

