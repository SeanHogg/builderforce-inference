//! Kernel launches for resident tensors. Every op only *enqueues* work; nothing
//! here waits on the GPU.
//!
//! Every launch goes through [`Gpu::launch`], which an open busy scope may hold back
//! for a moment (`busy/`). A launch therefore owns clones of its tensors, so their
//! device memory cannot be reused before the kernel is enqueued.

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;

use bfi_gguf::{TYPE_F16, TYPE_F32, TYPE_Q1_0, TYPE_Q8_0};

use super::{DeviceTensor, Gpu, KvBuffer, Weight};
use crate::RopeParams;
use crate::kernels::bytes::{F16Words, F32Words, Q1_0Words, Q8_0Words};
#[cfg(not(target_family = "wasm"))]
use crate::kernels::bytes::{Q4KWords, Q6KWords};
#[cfg(not(target_family = "wasm"))]
use crate::kernels::{attn_f16, gemm_k};
use crate::kernels::{elementwise_cubes, gemm, gemm_cubes, lanes, ops, rows};

type R = WgpuRuntime;

// Safety: every DeviceTensor / Weight records its exact element count at creation.
fn arr(t: &DeviceTensor) -> ArrayArg<R> {
    unsafe { ArrayArg::from_raw_parts(t.handle.clone(), t.len.max(1)) }
}

fn warr(w: &Weight) -> ArrayArg<R> {
    unsafe { ArrayArg::from_raw_parts(w.handle.clone(), w.words.max(1)) }
}

/// What [`Gpu::rope_neox`] rotates by.
#[derive(Clone)]
pub struct RopeTable {
    /// Each pair's angle per position.
    inv_freq: DeviceTensor,
    magnitude: f32,
}

impl From<&RopeTable> for RopeTable {
    fn from(table: &RopeTable) -> Self {
        table.clone()
    }
}

/// Plain inverse frequencies, for a kernel test: a model's table is [`Gpu::rope_table`]'s.
#[cfg(test)]
impl From<&DeviceTensor> for RopeTable {
    fn from(inv_freq: &DeviceTensor) -> Self {
        Self { inv_freq: inv_freq.clone(), magnitude: 1.0 }
    }
}

impl Gpu {
    /// Upload the table `params` rotate `head_dim`-wide heads by: the frequencies and the
    /// magnitude the CPU backend uses.
    pub fn rope_table(&self, params: &RopeParams, head_dim: usize) -> RopeTable {
        let inv_freq = self.upload_f32(&params.pairs(head_dim).inv_freq());
        RopeTable { inv_freq, magnitude: params.magnitude() }
    }

    /// `y[t, :] = W · x[t, :]` for `n_tokens` rows of `x` (`[n_tokens, n_in]`).
    pub fn matmul(&self, w: &Weight, x: &DeviceTensor, n_tokens: usize) -> DeviceTensor {
        debug_assert_eq!(x.len, n_tokens * w.n_in as usize);
        #[cfg(not(target_family = "wasm"))]
        if matches!(w.ggml_type, bfi_gguf::TYPE_Q4_K | bfi_gguf::TYPE_Q6_K) {
            return self.matmul_k(w, x, n_tokens);
        }
        let y = self.empty_f32(n_tokens * w.n_out as usize);
        let (count, row_stride) = gemm_cubes(w.n_out, n_tokens as u32);
        let (w, x, out) = (w.clone(), x.clone(), y.clone());
        self.launch(move |c| {
            macro_rules! launch {
                ($k:path $(, $tokens:expr)?) => {
                    unsafe {
                        $k(
                            c,
                            count,
                            lanes(),
                            warr(&w),
                            arr(&x),
                            arr(&out),
                            w.n_out,
                            w.n_in,
                            $($tokens,)?
                            row_stride,
                        )
                    }
                };
            }
            macro_rules! elems {
                ($format:ty) => {{
                    #[cfg(not(target_family = "wasm"))]
                    if n_tokens == 1 {
                        launch!(gemm::gemv_elems::launch_unchecked::<$format, R>);
                        return;
                    }
                    launch!(gemm::gemm_elems::launch_unchecked::<$format, R>, n_tokens as u32)
                }};
            }
            match w.ggml_type {
                TYPE_Q1_0 => launch!(gemm::gemm_q1_0::launch_unchecked::<R>, n_tokens as u32),
                TYPE_Q8_0 => elems!(Q8_0Words),
                TYPE_F16 => elems!(F16Words),
                TYPE_F32 => elems!(F32Words),
                other => unreachable!("upload_weight rejects GGML type {other}"),
            };
        });
        y
    }

    /// [`Self::matmul`] by a K-quant matrix ([`gemm_k`]).
    #[cfg(not(target_family = "wasm"))]
    fn matmul_k(&self, w: &Weight, x: &DeviceTensor, n_tokens: usize) -> DeviceTensor {
        let y = self.empty_f32(n_tokens * w.n_out as usize);
        let staged = n_tokens > gemm_k::MAX_TILE;
        let (rows, tile) = if staged { (gemm_k::STAGE, gemm_k::STAGE) } else { (gemm_k::ROWS, gemm_k::tile(n_tokens)) };
        let (count, row_stride) = gemm_k::cubes(w.n_out, rows as u32, n_tokens.div_ceil(tile) as u32);
        let (w, x, out) = (w.clone(), x.clone(), y.clone());
        self.launch(move |c| {
            macro_rules! launch {
                ($k:path, $weights:expr $(, $tile:expr)?) => {
                    unsafe {
                        $k(
                            c,
                            count,
                            lanes(),
                            gemm_k::WIDTH,
                            $weights,
                            ArrayArg::from_raw_parts(x.handle.clone(), x.len / gemm_k::WIDTH),
                            arr(&out),
                            w.n_out,
                            w.n_in,
                            n_tokens as u32,
                            row_stride,
                            $($tile,)?
                        )
                    }
                };
            }
            let vectors = || unsafe { ArrayArg::from_raw_parts(w.handle.clone(), w.words / gemm_k::WIDTH) };
            match (w.ggml_type == bfi_gguf::TYPE_Q4_K, staged) {
                (true, true) => launch!(gemm_k::gemm_staged_q4_k::launch_unchecked::<R>, vectors()),
                (true, false) => launch!(gemm_k::gemm_q4_k::launch_unchecked::<R>, vectors(), tile),
                (false, true) => launch!(gemm_k::gemm_staged_q6_k::launch_unchecked::<R>, warr(&w)),
                (false, false) => launch!(gemm_k::gemm_q6_k::launch_unchecked::<R>, warr(&w), tile),
            }
        });
        y
    }

    /// `out[t, :] = W[ids[t], :]` (W is `[n_vocab, n_embd]`, i.e. `n_out` rows of `n_in`).
    pub fn get_rows(&self, w: &Weight, ids: &DeviceTensor) -> DeviceTensor {
        let total = ids.len * w.n_in as usize;
        let y = self.empty_f32(total);
        let count = elementwise_cubes(total as u32);
        let (w, ids, out) = (w.clone(), ids.clone(), y.clone());
        self.launch(move |c| {
            macro_rules! launch {
                ($k:path) => {
                    unsafe { $k(c, count, lanes(), warr(&w), arr(&ids), arr(&out), w.n_in, total as u32) }
                };
            }
            match w.ggml_type {
                TYPE_Q1_0 => launch!(rows::get_rows::launch_unchecked::<Q1_0Words, R>),
                #[cfg(not(target_family = "wasm"))]
                bfi_gguf::TYPE_Q4_K => launch!(rows::get_rows::launch_unchecked::<Q4KWords, R>),
                #[cfg(not(target_family = "wasm"))]
                bfi_gguf::TYPE_Q6_K => launch!(rows::get_rows::launch_unchecked::<Q6KWords, R>),
                TYPE_Q8_0 => launch!(rows::get_rows::launch_unchecked::<Q8_0Words, R>),
                TYPE_F16 => launch!(rows::get_rows::launch_unchecked::<F16Words, R>),
                TYPE_F32 => launch!(rows::get_rows::launch_unchecked::<F32Words, R>),
                other => unreachable!("upload_weight rejects GGML type {other}"),
            };
        });
        y
    }

    /// RMSNorm over `rows` rows of width `d`; `w` has `d` elements.
    pub fn rms_norm(&self, x: &DeviceTensor, w: &DeviceTensor, rows: usize, d: usize, eps: f32) -> DeviceTensor {
        let y = self.empty_f32(rows * d);
        let (x, w, out) = (x.clone(), w.clone(), y.clone());
        self.launch(move |c| unsafe {
            ops::rms_norm_rows::launch_unchecked::<R>(
                c,
                CubeCount::Static(rows.max(1) as u32, 1, 1),
                lanes(),
                arr(&x),
                arr(&w),
                arr(&out),
                d as u32,
                eps,
            );
        });
        y
    }

    /// NEOX RoPE in place on `x` (`[n_tokens, n_heads, head_dim]`).
    /// `pos` holds `n_tokens` u32 positions; `table` is [`Self::rope_table`]'s.
    pub fn rope_neox(
        &self,
        x: &DeviceTensor,
        pos: &DeviceTensor,
        table: impl Into<RopeTable>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        let RopeTable { inv_freq, magnitude } = table.into();
        let half = inv_freq.len;
        let total = (n_tokens * n_heads * half) as u32;
        let (x, pos) = (x.clone(), pos.clone());
        self.launch(move |c| unsafe {
            ops::rope_neox::launch_unchecked::<R>(
                c,
                elementwise_cubes(total),
                lanes(),
                arr(&x),
                arr(&pos),
                arr(&inv_freq),
                n_heads as u32,
                head_dim as u32,
                half as u32,
                total,
                magnitude,
            );
        });
    }

    /// `dst[dst_off..dst_off + n] = src[src_off..src_off + n]`.
    pub fn copy(&self, src: &DeviceTensor, src_off: usize, dst: &DeviceTensor, dst_off: usize, n: usize) {
        let (src, dst) = (src.clone(), dst.clone());
        self.launch(move |c| unsafe {
            ops::copy_f32::launch_unchecked::<R>(
                c,
                elementwise_cubes(n as u32),
                lanes(),
                arr(&src),
                arr(&dst),
                src_off as u32,
                dst_off as u32,
                n as u32,
            );
        });
    }

    /// Append `n` f32 elements of `src` to `kv` at logical element `dst_off`
    /// (f16 caches pack pairs; `dst_off` and `n` must then be even).
    pub fn write_kv(&self, src: &DeviceTensor, kv: &KvBuffer, dst_off: usize, n: usize) {
        if !kv.f16 {
            self.copy(src, 0, &kv.words, dst_off, n);
            return;
        }
        debug_assert!(dst_off.is_multiple_of(2) && n.is_multiple_of(2), "f16 KV rows must be even");
        let n_words = (n / 2) as u32;
        let (src, words) = (src.clone(), kv.words.clone());
        self.launch(move |c| unsafe {
            ops::pack_f16::launch_unchecked::<R>(
                c,
                elementwise_cubes(n_words),
                lanes(),
                arr(&src),
                arr(&words),
                (dst_off / 2) as u32,
                n_words,
            );
        });
    }

    /// Causal GQA attention of `q` (`[n_tokens, hq, d]`, positions
    /// `n_past..n_past + n_tokens`) over a KV cache (`[ctx, hkv, d]`, f32 or f16)
    /// that already holds rows `0..n_past + n_tokens`. Returns `[n_tokens, hq, d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &DeviceTensor,
        k: &KvBuffer,
        v: &KvBuffer,
        n_tokens: usize,
        n_past: usize,
        hq: usize,
        hkv: usize,
        d: usize,
    ) -> DeviceTensor {
        let rows = n_tokens * hq;
        let s_len = n_past + n_tokens;
        let scores = self.empty_f32(rows * s_len);
        let scale = 1.0 / (d as f32).sqrt();
        let score_cubes = CubeCount::Static((s_len as u32).div_ceil(64).max(1), rows as u32, 1);
        let (q, k, s) = (q.clone(), k.clone(), scores.clone());
        self.launch(move |c| {
            #[cfg(not(target_family = "wasm"))]
            if k.f16 && d.is_multiple_of(attn_f16::STEP) {
                unsafe {
                    attn_f16::attn_scores::launch_unchecked::<R>(
                        c,
                        score_cubes,
                        lanes(),
                        attn_f16::WIDTH,
                        ArrayArg::from_raw_parts(q.handle.clone(), q.len / attn_f16::WIDTH),
                        ArrayArg::from_raw_parts(k.words.handle.clone(), k.words.len / attn_f16::WIDTH),
                        arr(&s),
                        hq as u32,
                        hkv as u32,
                        d as u32,
                        s_len as u32,
                        n_past as u32,
                        scale,
                    );
                }
                return;
            }
            macro_rules! scores {
                ($k:path) => {
                    unsafe {
                        $k(
                            c,
                            score_cubes,
                            lanes(),
                            arr(&q),
                            arr(&k.words),
                            arr(&s),
                            hq as u32,
                            hkv as u32,
                            d as u32,
                            s_len as u32,
                            n_past as u32,
                            scale,
                        )
                    }
                };
            }
            if k.f16 {
                scores!(ops::attn_scores::launch_unchecked::<F16Words, R>);
            } else {
                scores!(ops::attn_scores::launch_unchecked::<F32Words, R>);
            }
        });
        let s = scores.clone();
        self.launch(move |c| unsafe {
            ops::softmax_rows::launch_unchecked::<R>(
                c,
                CubeCount::Static(rows as u32, 1, 1),
                lanes(),
                arr(&s),
                s_len as u32,
            );
        });
        let total = rows * d;
        let y = self.empty_f32(total);
        let (v, out) = (v.clone(), y.clone());
        self.launch(move |c| {
            #[cfg(not(target_family = "wasm"))]
            if v.f16 && d.is_multiple_of(attn_f16::STEP) {
                unsafe {
                    attn_f16::attn_values::launch_unchecked::<R>(
                        c,
                        CubeCount::Static((d / attn_f16::STEP) as u32, rows as u32, 1),
                        lanes(),
                        attn_f16::WIDTH,
                        arr(&scores),
                        ArrayArg::from_raw_parts(v.words.handle.clone(), v.words.len / attn_f16::WIDTH),
                        arr(&out),
                        hq as u32,
                        hkv as u32,
                        d as u32,
                        s_len as u32,
                        n_past as u32,
                    );
                }
                return;
            }
            macro_rules! values {
                ($k:path) => {
                    unsafe {
                        $k(
                            c,
                            elementwise_cubes(total as u32),
                            lanes(),
                            arr(&scores),
                            arr(&v.words),
                            arr(&out),
                            hq as u32,
                            hkv as u32,
                            d as u32,
                            s_len as u32,
                            n_past as u32,
                            total as u32,
                        )
                    }
                };
            }
            if v.f16 {
                values!(ops::attn_values::launch_unchecked::<F16Words, R>);
            } else {
                values!(ops::attn_values::launch_unchecked::<F32Words, R>);
            }
        });
        y
    }

    /// `silu(g) · up`.
    pub fn swiglu(&self, g: &DeviceTensor, up: &DeviceTensor) -> DeviceTensor {
        let y = self.empty_f32(g.len);
        let (g, up, out) = (g.clone(), up.clone(), y.clone());
        self.launch(move |c| unsafe {
            ops::swiglu::launch_unchecked::<R>(
                c,
                elementwise_cubes(g.len as u32),
                lanes(),
                arr(&g),
                arr(&up),
                arr(&out),
                g.len as u32,
            );
        });
        y
    }

    /// `a += b`.
    pub fn add_inplace(&self, a: &DeviceTensor, b: &DeviceTensor) {
        let (a, b) = (a.clone(), b.clone());
        self.launch(move |c| unsafe {
            ops::add_inplace::launch_unchecked::<R>(
                c,
                elementwise_cubes(a.len as u32),
                lanes(),
                arr(&a),
                arr(&b),
                a.len as u32,
            );
        });
    }
}
