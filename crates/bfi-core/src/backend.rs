use crate::{compose, DType, Tensor};

#[derive(Clone, Debug)]
pub struct RopeParams {
    pub n_dims: usize,
    /// The context the frequencies were trained for, before any scaling (YaRN reads it).
    pub n_ctx: usize,
    pub freq_base: f32,
    /// `1 / factor` of a stretched context, 1 without scaling.
    pub freq_scale: f32,
    /// How much of YaRN's correction applies: 0 is none (`rope.rs` has the formula).
    pub ext_factor: f32,
    /// The magnitude of the rotation, before YaRN's own (0 reads as 1).
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// rope_dimension_count, often head_dim/2 * 2
    pub n_rot: usize,
    /// `rope` pairs dim `i` with `i + n_rot/2` (llama.cpp NEOX, qwen2/qwen3)
    /// instead of `i + 1` (GPT-J / llama).
    pub neox: bool,
}

/// One [`Backend::gated_delta_step`]: `t` tokens, `hk` Q/K heads, `hv` V heads (`hv % hk ==
/// 0`, V head `h` reads Q/K head `h % hk`), `d` wide each.
#[derive(Debug)]
pub struct GatedDeltaParams<'a> {
    /// `[t, hk, d]`, as is `k`.
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    /// `[t, hv, d]`
    pub v: &'a Tensor,
    /// `[t, hv]`: the log of the state's decay; `exp` is applied inside the kernel.
    pub g: &'a Tensor,
    /// `[t, hv]`: how much of the prediction error is written to the state.
    pub beta: &'a Tensor,
    /// `[hv, d, d]` recurrent state, zeros before the first token; a row per V component.
    pub state: &'a mut Tensor,
}

/// The sliding window of [`Backend::attention_cached_window`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyWindow {
    /// Keys each query row sees, its own position's included.
    pub keys: usize,
    /// Tokens of the whole forward step the queries are a chunk of: it picks the thread
    /// pool, so every chunk of a step runs where the rest of the step does.
    pub n_tokens: usize,
}

impl KeyWindow {
    /// The first key a query at absolute position `p` sees (llama.cpp
    /// `LLAMA_SWA_TYPE_STANDARD`: key `p0` is masked when `p - p0 >= keys`).
    pub fn first_key(&self, p: usize) -> usize {
        (p + 1).saturating_sub(self.keys)
    }
}

pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    fn alloc(&self, shape: &[usize], dtype: DType) -> anyhow::Result<Tensor>;
    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor>;
    /// [`Self::upload_f32`] of data the caller is done with: a backend with host storage
    /// keeps the buffer instead of copying it.
    fn upload_f32_vec(&self, shape: &[usize], data: Vec<f32>) -> anyhow::Result<Tensor> {
        self.upload_f32(shape, &data)
    }
    /// Host→device upload of F32 data (PRD 5.2 `upload`).
    fn upload(&self, shape: &[usize], data: &[f32]) -> anyhow::Result<Tensor> {
        self.upload_f32(shape, data)
    }
    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor>;
    /// [`Self::upload_quant`], which may take the memory of `spare`, a weight the caller is done
    /// with, for the new one. The default frees `spare`, before the new one asks for memory.
    fn upload_quant_in(&self, spare: Option<Tensor>, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        drop(spare);
        self.upload_quant(shape, dtype, bytes)
    }
    /// [`Self::upload_quant`] of a matrix that is only read by row (an embedding table, a
    /// fused weight about to be split), never multiplied: a backend that reorders weights for
    /// its matmuls keeps this one as it is.
    fn upload_table(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> anyhow::Result<Tensor> {
        self.upload_quant(shape, dtype, bytes)
    }
    /// Like [`Self::upload_quant`], transferring a completed stream buffer.
    fn upload_quant_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        self.upload_quant(shape, dtype, &bytes)
    }
    /// Like [`Self::upload_table`], transferring a completed stream buffer.
    fn upload_table_vec(&self, shape: &[usize], dtype: DType, bytes: Vec<u8>) -> anyhow::Result<Tensor> {
        self.upload_table(shape, dtype, &bytes)
    }
    /// Dequantize to F32.
    fn dequant(&self, t: &Tensor) -> anyhow::Result<Tensor>;
    /// `weights`: `[n_out, n_in]` quantized or F32; `x`: `[n_tokens, n_in]` F32; out: `[n_tokens, n_out]` F32.
    fn matmul_q(&self, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor>;
    /// [`Self::matmul_q`], which may take `spare`, the values of a result the caller is done
    /// with, for its output ([`Self::matmul_swiglu_in`]). The default frees `spare`.
    fn matmul_q_in(&self, spare: Vec<f32>, weights: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        drop(spare);
        self.matmul_q(weights, x)
    }
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> anyhow::Result<Tensor>;
    /// `x` is `[n_tokens, n_heads, head_dim]`.
    fn rope(&self, x: &mut Tensor, pos: &[i32], params: &RopeParams) -> anyhow::Result<()>;
    /// Softmax over the last dim. On the CPU a non-finite entry (`±inf`, NaN) weighs 0
    /// and a row with no finite entry, or holding `+inf`, is all zeros (`cpu::elementwise`).
    fn softmax_inplace(&self, x: &mut Tensor) -> anyhow::Result<()>;
    /// Softmax over the last dim, returning a new tensor (PRD 5.2 `softmax`).
    fn softmax(&self, x: &Tensor) -> anyhow::Result<Tensor> {
        let mut y = x.clone();
        self.softmax_inplace(&mut y)?;
        Ok(y)
    }
    fn silu(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    /// `silu(gate) * up`
    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> anyhow::Result<Tensor>;
    fn sigmoid(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    fn softplus(&self, x: &Tensor) -> anyhow::Result<Tensor>;
    /// L2 normalize along the last dim.
    fn l2_norm(&self, x: &Tensor, eps: f32) -> anyhow::Result<Tensor>;
    /// Causal depthwise conv over time of `x` (`[tokens, channels]`), the rows after those
    /// of the calls before. `kernel` is `[k_len, channels]`: its first row weighs the oldest
    /// token. `history` holds the last `min(n, k_len - 1)` input rows (`None` before the
    /// first token) and is advanced past `x`.
    fn conv1d_causal(&self, x: Tensor, kernel: &Tensor, history: &mut Option<Tensor>) -> anyhow::Result<Tensor>;
    /// The normalized Walsh-Hadamard transform of every `block` (a power of two) of values
    /// of each row, in place: of `x ⊙ signs`, or with `inverse` the transform times `signs`.
    fn hadamard(&self, x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> anyhow::Result<()>;
    /// The gated delta net over `p`'s tokens, advancing its state; `[t, hv, d]`.
    fn gated_delta_step(&self, p: GatedDeltaParams<'_>) -> anyhow::Result<Tensor>;
    /// `q`: `[t, hq, d]`, `k`: `[tk, hkv, d]`, `v`: `[tk, hkv, d]`; GQA: `hq % hkv == 0`.
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> anyhow::Result<Tensor>;
    fn add(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor>;
    fn mul(&self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor>;
    /// `weight` `[n_vocab, n_embd]` maybe quant; out `[ids.len(), n_embd]` F32.
    fn get_rows(&self, weight: &Tensor, ids: &[i32]) -> anyhow::Result<Tensor>;

    // Fused ops. Each default composes the ops above; a backend may override one to
    // share the activation work and run it as one pass, with the same results.

    /// `x · Wᵢᵀ` for every `ws[i]` against the same `x` (Q/K/V).
    fn matmul_many(&self, ws: &[&Tensor], x: &Tensor) -> anyhow::Result<Vec<Tensor>> {
        ws.iter().map(|w| self.matmul_q(w, x)).collect()
    }
    /// `swiglu(x · Gᵀ, x · Uᵀ)`.
    fn matmul_swiglu(&self, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<Tensor> {
        compose::matmul_swiglu(self, gate, up, x)
    }
    /// [`Backend::matmul_swiglu`], which may take `spare`, the values of a result the caller is
    /// done with, for its output: a long prompt's result is new pages from the system every
    /// time it is allocated. The flag is true when the result's values are worth handing to
    /// the next call as its `spare`: only a fused CPU result is. The default frees `spare`.
    fn matmul_swiglu_in(&self, spare: Vec<f32>, gate: &Tensor, up: &Tensor, x: &Tensor) -> anyhow::Result<(Tensor, bool)> {
        drop(spare);
        Ok((self.matmul_swiglu(gate, up, x)?, false))
    }
    /// `add(residual, x · Wᵀ)`.
    fn matmul_add(&self, w: &Tensor, x: &Tensor, residual: &Tensor) -> anyhow::Result<Tensor> {
        compose::matmul_add(self, w, x, residual)
    }
    /// Write `rows` (`[t, hkv, d]` F32) into the KV cache `cache` (`[cap, hkv, d]`) at row
    /// `offset`, in the cache's own dtype. The default stores F32 caches only.
    fn kv_store(&self, cache: &mut Tensor, offset: usize, rows: &Tensor) -> anyhow::Result<()> {
        compose::kv_store_f32(cache, offset, rows)
    }
    /// [`Backend::attention`] of `q` over the first `n_kv` rows of the KV caches (as
    /// [`Backend::kv_store`] wrote them), causal with `q`'s rows the LAST of the `n_kv`.
    fn attention_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize) -> anyhow::Result<Tensor> {
        compose::attention_cached(self, q, k, v, n_kv)
    }
    /// [`Backend::attention_cached`] with each query row (at position `p`) also blind to
    /// keys before `p + 1 - window.keys` (llama.cpp `LLAMA_SWA_TYPE_STANDARD`), every row equal
    /// bit for bit to `attention_cached` of that row alone over its window's keys. The caches
    /// are whole: a backend reads no row before the first query's window. `None`:
    /// this backend has no windowed attention, and the caller attends row by row.
    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n_kv: usize, window: KeyWindow) -> anyhow::Result<Option<Tensor>> {
        let _ = (q, k, v, n_kv, window);
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_starts_w_minus_one_keys_back() {
        let first = |p| KeyWindow { keys: 4, n_tokens: 1 }.first_key(p);
        assert_eq!((first(0), first(3), first(4), first(9)), (0, 0, 1, 6));
    }
}
