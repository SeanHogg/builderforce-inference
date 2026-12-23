//! qwen35 loading: the header (config, layer kinds, rope sections) and the weights.

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, DType, Tensor};
use bfi_gguf::{GgufFile, MetaValue, ModelHeader};

use super::{AttnKind, Qwen35Config, Qwen35Layer, ARCH_NAME};
use crate::tutil;

/// Default 3+1 hybrid: full attention iff `(il + 1) % 4 == 0` (~25%).
pub(crate) fn default_is_recurrent(il: usize) -> bool {
    !(il + 1).is_multiple_of(4)
}

fn is_linear_kind(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "linear_attention" | "recurrent" | "gated_delta" | "delta_net" | "ssm" | "linear"
    )
}

fn is_full_kind(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "full_attention" | "attention" | "full" | "mha" | "softmax"
    )
}

fn parse_layer_kinds(h: &ModelHeader, n_layer: usize) -> Vec<bool> {
    let key = format!("{ARCH_NAME}.attention.layer_types");
    if let Some(v) = h.get(&key) {
        if let Some(ss) = v.as_string_array() {
            return (0..n_layer)
                .map(|i| match ss.get(i) {
                    Some(s) if is_full_kind(s) => false,
                    Some(s) if is_linear_kind(s) => true,
                    _ => default_is_recurrent(i),
                })
                .collect();
        }
        if let MetaValue::Array(items) = v {
            return (0..n_layer)
                .map(|i| match items.get(i).and_then(|x| x.as_u64()) {
                    Some(0) => false,
                    Some(_) => true,
                    None => default_is_recurrent(i),
                })
                .collect();
        }
    }
    (0..n_layer).map(default_is_recurrent).collect()
}

pub(super) fn rope_sections(h: &ModelHeader, n_rot: usize) -> [usize; 4] {
    let key = format!("{ARCH_NAME}.rope.dimension_sections");
    if let Some(MetaValue::Array(items)) = h.get(&key) {
        let mut s = [0usize; 4];
        for (i, it) in items.iter().take(4).enumerate() {
            s[i] = it.as_u64().unwrap_or(0) as usize;
        }
        if s.iter().copied().sum::<usize>() > 0 {
            return s;
        }
    }
    [n_rot, 0, 0, 0]
}

pub(super) fn parse_config(h: &ModelHeader) -> anyhow::Result<Qwen35Config> {
    let n_layer = arch_usize(h, "block_count")?;
    let n_embd = arch_usize(h, "embedding_length")?;
    let n_ff = arch_usize(h, "feed_forward_length")?;
    let n_ctx = arch_usize(h, "context_length")?;
    let n_head = arch_usize(h, "attention.head_count")?;
    let n_head_kv = h
        .arch_u64("attention.head_count_kv")
        .map(|v| v as usize)
        .unwrap_or(n_head);
    ensure!(n_head > 0 && n_head_kv > 0, "head counts must be > 0");
    ensure!(
        n_head % n_head_kv == 0,
        "GQA: n_head {n_head} % n_head_kv {n_head_kv} != 0"
    );
    let head_dim = h
        .arch_u64("attention.key_length")
        .map(|v| v as usize)
        .unwrap_or_else(|| n_embd / n_head);
    ensure!(head_dim > 0, "head_dim must be > 0");
    let rms_eps = h
        .arch_f64("attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6) as f32;
    let rope_freq_base = h.arch_f64("rope.freq_base").unwrap_or(1_000_000.0) as f32;
    let n_rot = h
        .arch_u64("rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    let layer_recurrent = parse_layer_kinds(h, n_layer);
    ensure!(
        layer_recurrent.len() == n_layer,
        "layer_types len {} != block_count {n_layer}",
        layer_recurrent.len()
    );
    Ok(Qwen35Config {
        n_layer,
        n_embd,
        n_ff,
        n_vocab: 0,
        n_ctx,
        n_head,
        n_head_kv,
        head_dim,
        rms_eps,
        rope_freq_base,
        n_rot,
        layer_recurrent,
        kv_dtype: crate::kv_cache::effective(crate::kv_cache::kv_dtype(), head_dim),
    })
}

fn arch_usize(h: &ModelHeader, field: &str) -> anyhow::Result<usize> {
    h.arch_u64(field)
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("missing GGUF metadata {}.{field}", ARCH_NAME))
}

pub(super) fn load_layer(
    file: &GgufFile,
    backend: &dyn Backend,
    i: usize,
    cfg: &Qwen35Config,
) -> anyhow::Result<Qwen35Layer> {
    let p = format!("blk.{i}");
    let attn = if cfg.layer_recurrent[i] {
        AttnKind::Delta {
            conv: load_optional(
                file,
                backend,
                &[
                    &format!("{p}.ssm_conv1d.weight"),
                    &format!("{p}.conv1d.weight"),
                ],
            )?,
            a_gate: load_optional(
                file,
                backend,
                &[
                    &format!("{p}.attn_gate.weight"),
                    &format!("{p}.ssm_in.weight"),
                ],
            )?,
            beta: load_optional(
                file,
                backend,
                &[
                    &format!("{p}.ssm_dt.weight"),
                    &format!("{p}.attn_beta.weight"),
                ],
            )?,
        }
    } else {
        AttnKind::Full {
            q_norm: load_weight(file, backend, &format!("{p}.attn_q_norm.weight"))?,
            k_norm: load_weight(file, backend, &format!("{p}.attn_k_norm.weight"))?,
        }
    };
    Qwen35Layer {
        attn,
        attn_norm: load_weight(file, backend, &format!("{p}.attn_norm.weight"))?,
        wq: load_weight(file, backend, &format!("{p}.attn_q.weight"))?,
        wk: load_weight(file, backend, &format!("{p}.attn_k.weight"))?,
        wv: load_weight(file, backend, &format!("{p}.attn_v.weight"))?,
        wo: load_weight(file, backend, &format!("{p}.attn_output.weight"))?,
        ffn_norm: load_weight(file, backend, &format!("{p}.ffn_norm.weight"))?,
        gate: load_weight(file, backend, &format!("{p}.ffn_gate.weight"))?,
        up: load_weight(file, backend, &format!("{p}.ffn_up.weight"))?,
        down: load_weight(file, backend, &format!("{p}.ffn_down.weight"))?,
    }
    .checked(cfg, i)
}

impl Qwen35Layer {
    fn checked(self, cfg: &Qwen35Config, i: usize) -> anyhow::Result<Self> {
        let q_out = cfg.n_head * cfg.head_dim;
        let kv_out = cfg.n_head_kv * cfg.head_dim;
        check_in_out(&self.wq, cfg.n_embd, q_out, i, "attn_q")?;
        check_in_out(&self.wk, cfg.n_embd, kv_out, i, "attn_k")?;
        check_in_out(&self.wv, cfg.n_embd, kv_out, i, "attn_v")?;
        check_in_out(&self.wo, q_out, cfg.n_embd, i, "attn_output")?;
        check_in_out(&self.gate, cfg.n_embd, cfg.n_ff, i, "ffn_gate")?;
        check_in_out(&self.up, cfg.n_embd, cfg.n_ff, i, "ffn_up")?;
        check_in_out(&self.down, cfg.n_ff, cfg.n_embd, i, "ffn_down")?;
        match &self.attn {
            AttnKind::Full { q_norm, k_norm } => {
                ensure!(
                    last_dim(q_norm) == cfg.head_dim,
                    "blk.{i}.attn_q_norm last dim {} != head_dim {}",
                    last_dim(q_norm),
                    cfg.head_dim
                );
                ensure!(
                    last_dim(k_norm) == cfg.head_dim,
                    "blk.{i}.attn_k_norm last dim {} != head_dim {}",
                    last_dim(k_norm),
                    cfg.head_dim
                );
            }
            AttnKind::Delta {
                a_gate,
                beta,
                conv,
            } => {
                if let Some(w) = a_gate {
                    check_in_out(w, cfg.n_embd, cfg.n_head_kv, i, "attn_gate")?;
                }
                if let Some(w) = beta {
                    check_in_out(w, cfg.n_embd, cfg.n_head_kv, i, "ssm_dt")?;
                }
                if let Some(ker) = conv {
                    let channels = q_out + 2 * kv_out;
                    match ker.shape.as_slice() {
                        [_] => {}
                        &[ch, _] if ch == channels => {}
                        other => {
                            anyhow::bail!(
                                "blk.{i}.ssm_conv1d shape {other:?} vs mixed channels {channels}"
                            )
                        }
                    }
                }
            }
        }
        Ok(self)
    }
}

fn check_in_out(
    w: &Tensor,
    n_in: usize,
    n_out: usize,
    layer: usize,
    name: &str,
) -> anyhow::Result<()> {
    ensure!(
        w.shape.len() >= 2,
        "blk.{layer}.{name} expected rank >= 2, got {:?}",
        w.shape
    );
    let got_in = *w.shape.last().unwrap();
    let got_out = w.n_elems() / got_in;
    ensure!(
        got_in == n_in && got_out == n_out,
        "blk.{layer}.{name} shape {:?} (in={got_in} out={got_out}) != expected in={n_in} out={n_out}",
        w.shape
    );
    Ok(())
}

fn last_dim(t: &Tensor) -> usize {
    t.shape.last().copied().unwrap_or(0)
}

fn load_optional(
    file: &GgufFile,
    backend: &dyn Backend,
    names: &[&str],
) -> anyhow::Result<Option<Tensor>> {
    for n in names {
        if file.header().tensor(n).is_ok() {
            return Ok(Some(load_weight(file, backend, n)?));
        }
    }
    Ok(None)
}

fn is_mtp_name(name: &str, n_layer: usize) -> bool {
    if name.starts_with("mtp.") || name.starts_with("nextn.") {
        return true;
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx, _)) = rest.split_once('.') {
            if let Ok(i) = idx.parse::<usize>() {
                return i >= n_layer;
            }
        }
    }
    false
}

pub(super) fn load_mtp(
    file: &GgufFile,
    backend: &dyn Backend,
    n_layer: usize,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut out = Vec::new();
    for t in &file.header().tensors {
        if is_mtp_name(&t.name, n_layer) {
            let w = load_weight(file, backend, &t.name)?;
            out.push((t.name.clone(), w));
        }
    }
    Ok(out)
}

pub(super) fn load_weight(file: &GgufFile, backend: &dyn Backend, name: &str) -> anyhow::Result<Tensor> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let shape = tutil::logical_shape(&info.dims);
    let bytes = file.tensor_bytes(name)?;
    if tutil::is_f32(info.ggml_type) {
        let data = tutil::f32_from_le_bytes(bytes)?;
        backend.upload_f32(&shape, &data)
    } else {
        let dtype = DType::from_ggml(info.ggml_type).ok_or_else(|| {
            anyhow!(
                "unsupported ggml type {} for tensor {name}",
                info.ggml_type
            )
        })?;
        backend.upload_quant(&shape, dtype, bytes)
    }
}

#[cfg(test)]
mod layer_kind_tests {
    use super::*;

    #[test]
    fn default_pattern_is_three_linear_one_full() {
        let rec: Vec<bool> = (0..8).map(default_is_recurrent).collect();
        assert_eq!(
            rec,
            vec![true, true, true, false, true, true, true, false]
        );
        assert_eq!(rec.iter().filter(|r| **r).count(), 6);
        assert!(default_is_recurrent(0));
        assert!(!default_is_recurrent(3));
    }

    /// Bonsai 2 27B uses n_layer=48 (bench-kernel `SYNTH_LAYERS`). 3+1 hybrid:
    /// full iff `(il+1)%4==0` → 12 full-attn, 36 gated-delta.
    #[test]
    fn bonsai_27b_48_layers_three_plus_one_is_12_full_36_delta() {
        let rec: Vec<bool> = (0..48).map(default_is_recurrent).collect();
        assert_eq!(rec.iter().filter(|r| **r).count(), 36);
        assert_eq!(rec.iter().filter(|r| !**r).count(), 12);
        assert!(default_is_recurrent(0));
        assert!(!default_is_recurrent(3));
        assert!(!default_is_recurrent(47));
    }

    #[test]
    fn mtp_name_detection() {
        assert!(is_mtp_name("mtp.0.output_norm.weight", 4));
        assert!(is_mtp_name("nextn.0.attn_norm.weight", 4));
        assert!(is_mtp_name("blk.4.attn_q.weight", 4));
        assert!(!is_mtp_name("blk.3.attn_q.weight", 4));
        assert!(!is_mtp_name("token_embd.weight", 4));
    }
}
