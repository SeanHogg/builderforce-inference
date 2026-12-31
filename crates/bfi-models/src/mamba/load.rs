//! Mamba-1 host GGUF layout. Dimensions here follow GGUF order (input width first).
//! The recurrent kernels read the convolution and A directly as F32. The shared
//! weight loader widens vectors and keeps the projection matrices packed.
use anyhow::{ensure, Context, Result};
use bfi_gguf::{MetaValue, TYPE_BF16, TYPE_F16, TYPE_F32};

use super::{Arc, Backend, Config, GgufFile, Layer, Mamba, Model, ModelHeader, ARCH_NAME};
use crate::streamed::{required, Assemble, StreamContext, StreamedConfig, Take};
use crate::weights::{placed_type, WeightSource};

fn dimension(h: &ModelHeader, key: &str, max: usize) -> Result<usize> {
    let name = format!("{ARCH_NAME}.{key}");
    let raw = h.get(&name).with_context(|| format!("missing GGUF metadata {name}"))?;
    ensure!(!matches!(raw, MetaValue::Bool(_)), "invalid GGUF metadata {name}");
    let value = raw.as_u64().with_context(|| format!("invalid GGUF metadata {name}"))?;
    ensure!((1..=max as u64).contains(&value), "{name} {value} is outside 1..={max}");
    Ok(value as usize)
}

pub(super) fn config(h: &ModelHeader) -> Result<Config> {
    crate::hadamard::check_architecture(h, ARCH_NAME)?;
    let ctx = dimension(h, "context_length", crate::qwen3::MAX_CONTEXT)?;
    // Preserve the registry-wide refusal of unsupported RoPE tensors and keys.
    let scaling = crate::rope_scaling::RopeScaling::parse(h, ARCH_NAME, ctx)?;
    ensure!(scaling.freq_scale == 1.0 && scaling.ext_factor == 0.0, "mamba: rotary scaling is unsupported");
    if let Some(v) = h.get("mamba.ssm.dt_b_c_rms") {
        ensure!(v.as_u64() == Some(0), "mamba.ssm.dt_b_c_rms is unsupported");
    }
    let layers = dimension(h, "block_count", 512)?;
    let size = |key| dimension(h, key, 1 << 20);
    let width = size("embedding_length")?;
    let inner = size("ssm.inner_size")?;
    let rank = size("ssm.time_step_rank")?;
    let state = size("ssm.state_size")?;
    let conv = size("ssm.conv_kernel")?;
    let eps = h.arch_f64("attention.layer_norm_rms_epsilon").context("missing mamba.attention.layer_norm_rms_epsilon")? as f32;
    ensure!(eps.is_finite() && eps > 0.0, "mamba: invalid RMS epsilon");
    // Same per-layer guard as the hybrid decoder. Check the full allocation as
    // well, before shape() sizes its bytes or the backend touches any weights.
    let cells = inner.checked_mul(conv - 1 + state).context("mamba state size overflow")?;
    ensure!(cells <= 1 << 24, "mamba: too many recurrent state values per layer");
    ensure!(cells.checked_mul(layers).and_then(|n| n.checked_mul(4)).is_some_and(|n| n <= isize::MAX as usize),
        "mamba: recurrent state does not fit address space");
    let embedding = h.tensor("token_embd.weight")?;
    let vocab = *embedding.dims.get(1).context("mamba: token_embd.weight must be a matrix")?;
    ensure!((1..=i32::MAX as u64).contains(&vocab), "mamba: invalid vocabulary size {vocab}");
    let vocab = vocab as usize;
    if let Some(tokens) = h.get("tokenizer.ggml.tokens") {
        ensure!(matches!(tokens, MetaValue::Array(items) if items.len() == vocab), "mamba: token table size differs from embedding");
    }
    let untied = h.tensor("output.weight").is_ok();
    let c = Config { layers, width, vocab, ctx, inner, state, conv, rank, eps, untied };
    validate(h, &c)?;
    Ok(c)
}

fn validate(h: &ModelHeader, c: &Config) -> Result<()> {
    let check = |name: &str, dims: &[usize], direct: bool| -> Result<()> {
        let t = h.tensor(name).with_context(|| format!("mamba: missing {name}"))?;
        ensure!(t.dims.iter().copied().eq(dims.iter().map(|&n| n as u64)),
            "mamba: {name} expected {dims:?}, got {:?}", t.dims);
        let (ty, _) = placed_type(name, t.ggml_type)?;
        ensure!(!direct || t.ggml_type == TYPE_F32, "mamba: {name} requires F32");
        ensure!(dims.len() != 1 || matches!(t.ggml_type, TYPE_F32 | TYPE_F16 | TYPE_BF16),
            "mamba: {name} must be a floating point vector");
        ensure!(dims[0].is_multiple_of(ty.block_elems), "mamba: {name} row splits a quantization block");
        ensure!(t.nbytes()? <= isize::MAX as u64, "mamba: {name} exceeds address space");
        Ok(())
    };
    check("token_embd.weight", &[c.width, c.vocab], false)?;
    check("output_norm.weight", &[c.width], false)?;
    if c.untied {
        check("output.weight", &[c.width, c.vocab], false)?;
    }
    for i in 0..c.layers {
        let layer = |name: &str, dims: &[usize], direct| check(&format!("blk.{i}.{name}"), dims, direct);
        layer("attn_norm.weight", &[c.width], false)?;
        layer("ssm_in.weight", &[c.width, 2 * c.inner], false)?;
        layer("ssm_conv1d.weight", &[c.conv, c.inner], true)?;
        layer("ssm_conv1d.bias", &[c.inner], false)?;
        layer("ssm_x.weight", &[c.inner, c.rank + 2 * c.state], false)?;
        layer("ssm_dt.weight", &[c.rank, c.inner], false)?;
        layer("ssm_dt.bias", &[c.inner], false)?;
        layer("ssm_a", &[c.state, c.inner], true)?;
        layer("ssm_d", &[c.inner], false)?;
        layer("ssm_out.weight", &[c.inner, c.width], false)?;
    }
    ensure!(h.tensors.len() == 2 + usize::from(c.untied) + 10 * c.layers, "mamba: unexpected extra tensors");
    Ok(())
}

pub(super) fn model(file: &GgufFile, backend: Arc<dyn Backend>) -> Result<Box<dyn Model>> {
    let cfg = config(file.header())?;
    let src = WeightSource::new(file, None);
    Ok(Box::new(cfg.assemble(backend, &mut |b, name| src.optional(b, name))?))
}

impl StreamedConfig for Config {
    fn context(&mut self) -> StreamContext<'_> {
        StreamContext::Recurrent { shape: self.shape(), limit: &mut self.ctx }
    }
}

impl Assemble for Config {
    type Built = Mamba;

    fn assemble(self, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> Result<Mamba> {
        let cfg = self;
        let b = backend.as_ref();
        let embedding = required(take, b, "token_embd.weight")?;
        let norm = required(take, b, "output_norm.weight")?;
        let output = cfg.untied.then(|| required(take, b, "output.weight")).transpose()?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let mut get = |name| required(take, b, &format!("blk.{i}.{name}"));
            layers.push(Layer {
                norm: get("attn_norm.weight")?,
                input: get("ssm_in.weight")?,
                kernel: get("ssm_conv1d.weight")?,
                bias: get("ssm_conv1d.bias")?,
                x: get("ssm_x.weight")?,
                dt: get("ssm_dt.weight")?,
                dt_bias: get("ssm_dt.bias")?,
                a: get("ssm_a")?,
                d: get("ssm_d")?,
                output: get("ssm_out.weight")?,
            });
        }
        Ok(Mamba { backend, recurrent: vec![true; cfg.layers], cfg, embedding, norm, output, layers })
    }
}
