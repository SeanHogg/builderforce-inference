//! qwen35 loading: the header (config, layer kinds, rope sections) and the weights.

use anyhow::{ensure, Context};
use bfi_core::{Backend, Tensor};
use bfi_gguf::{MetaValue, ModelHeader};

use super::delta::{DeltaAttn, DeltaDims};
use super::full::FullAttn;
use super::projections::LayerSource;
use super::{Attn, Qwen35Config, Qwen35Layer, ARCH_NAME};
use crate::dense::{Ffn, LayerDims};
use crate::hadamard::Folding;
use crate::weights::{refuse_biases, WeightSource};

/// Default 3+1 hybrid: full attention iff `(il + 1) % 4 == 0` (~25%).
pub(crate) fn default_is_recurrent(il: usize) -> bool {
    !(il + 1).is_multiple_of(4)
}

/// Refuse rope sections bfi cannot run. llama.cpp rotates qwen35's pairs by one of four
/// positions, interleaved (`GGML_ROPE_TYPE_IMROPE`): pair `i`, taken modulo the sections'
/// sum, uses position `i % 3` (time, height, width) while that section has room, else the
/// fourth. A text token's first three positions are its index, so its rotation is the
/// plain one of qwen3, whatever the sections are. Its fourth is 0: such a pair would stand
/// still, and no known model has one.
pub(super) fn check_rope_sections(h: &ModelHeader, n_rot: usize) -> anyhow::Result<()> {
    let Some(MetaValue::Array(items)) = h.get(&format!("{ARCH_NAME}.rope.dimension_sections")) else {
        return Ok(());
    };
    let sections = [0, 1, 2, 3].map(|i| items.get(i).and_then(MetaValue::as_u64).unwrap_or(0));
    let total = sections.iter().try_fold(0u64, |sum, s| sum.checked_add(*s));
    let total = total.with_context(|| format!("rope.dimension_sections {sections:?} overflow"))?;
    // Past `total` pairs the pattern repeats, and section `s` runs out of room at pair
    // `3 · sections[s] + s`: the first such pair, without a scan the header could make long.
    let still = (0..3u64).map(|s| sections[s as usize].saturating_mul(3).saturating_add(s)).min().unwrap_or(0);
    let pairs = total.min(n_rot as u64 / 2);
    ensure!(still >= pairs, "rope.dimension_sections {sections:?}: pair {still} of {n_rot} dims follows the 4th position");
    Ok(())
}

pub(super) fn parse_config(h: &ModelHeader) -> anyhow::Result<Qwen35Config> {
    let mut base = crate::qwen3::parse_attention_config(h, ARCH_NAME)?;
    // `block_count` includes the MTP blocks, which are not run.
    base.n_layer = crate::layer_kinds::trunk_layers(h, ARCH_NAME).min(base.n_layer);
    ensure!(base.n_layer > 0, "{ARCH_NAME}: every block is an MTP block, there is nothing to run");
    ensure!(base.n_rot <= base.head_dim, "rope.dimension_count {} is wider than a head of {}", base.n_rot, base.head_dim);
    refuse_biases(h, ARCH_NAME, |name| name.ends_with(".ssm_dt.bias") || is_mtp_name(name, base.n_layer))?;
    check_rope_sections(h, base.n_rot)?;
    let layer_recurrent = crate::layer_kinds::recurrent_layers(h, ARCH_NAME, base.n_layer);
    let delta = layer_recurrent.contains(&true).then(|| DeltaDims::parse(h)).transpose()?;
    let folding = Folding::parse(h, delta.map(|d| d.heads()))?;
    Ok(Qwen35Config { base, layer_recurrent, delta, folding })
}

pub(super) fn load_layer(
    src: WeightSource<'_>,
    backend: &dyn Backend,
    i: usize,
    cfg: &Qwen35Config,
) -> anyhow::Result<Qwen35Layer> {
    let at = LayerSource { src, backend, layer: i, folding: cfg.folding.as_ref() };
    let dims = cfg.layer_dims();
    let LayerDims { n_embd, n_ff, .. } = dims;
    let attn = match cfg.delta.filter(|_| cfg.layer_recurrent[i]) {
        Some(delta) => Attn::Delta(DeltaAttn::load(at, delta, n_embd)?),
        None => Attn::Full(FullAttn::load(at, &dims)?),
    };
    Ok(Qwen35Layer {
        attn_norm: at.vector("attn_norm.weight", n_embd)?,
        attn,
        ffn: Ffn {
            norm: at.vector("post_attention_norm.weight", n_embd)?,
            gate: at.matrix("ffn_gate.weight", n_embd, n_ff)?,
            up: at.matrix("ffn_up.weight", n_embd, n_ff)?,
            down: at.matrix("ffn_down.weight", n_ff, n_embd)?,
            folds: [at.fold(&["ffn_gate.weight", "ffn_up.weight"], n_embd)?, at.fold(&["ffn_down.weight"], n_ff)?],
        },
    })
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
    src: WeightSource<'_>,
    backend: &dyn Backend,
    n_layer: usize,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut out = Vec::new();
    for t in &src.header().tensors {
        if is_mtp_name(&t.name, n_layer) {
            let w = src.load(backend, &t.name)?;
            out.push((t.name.clone(), w));
        }
    }
    Ok(out)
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

    /// 48 layers, the bench kernel's `SYNTH_LAYERS` (Bonsai 2 27B itself has 64). 3+1 hybrid:
    /// full iff `(il+1)%4==0` → 12 full-attn, 36 gated-delta.
    #[test]
    fn forty_eight_layers_three_plus_one_is_12_full_36_delta() {
        let rec: Vec<bool> = (0..48).map(default_is_recurrent).collect();
        assert_eq!(rec.iter().filter(|r| **r).count(), 36);
        assert_eq!(rec.iter().filter(|r| !**r).count(), 12);
        assert!(default_is_recurrent(0));
        assert!(!default_is_recurrent(3));
        assert!(!default_is_recurrent(47));
    }

    #[test]
    fn regression_a_text_token_rotates_every_pair_of_the_known_sections() {
        // regression: the sections were read as consecutive runs of dims, each restarting
        // the frequencies. They only pick a position, and for text all three are equal.
        let check = |sections: &[u32], n_rot| {
            let mut meta = std::collections::BTreeMap::new();
            let items = sections.iter().map(|&s| MetaValue::U32(s)).collect();
            meta.insert("qwen35.rope.dimension_sections".to_string(), MetaValue::Array(items));
            let bytes = bfi_gguf::writer::write_gguf(&meta, &[]).unwrap();
            check_rope_sections(&ModelHeader::from_bytes(&bytes).unwrap(), n_rot)
        };
        check(&[11, 11, 10, 0], 64).unwrap();
        check(&[2, 2, 0, 0], 4).unwrap();
        check(&[0, 0, 0, 0], 64).unwrap();
        assert!(check(&[8, 8, 8, 8], 64).is_err(), "pairs 24..32 follow the fourth position");
        assert!(check(&[11, 11, 0, 10], 64).is_err(), "pair 2 has no width section");
        check(&[8, 8, 8, 8], 48).unwrap();
        check(&[1, 1, 1, 0], 64).unwrap();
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
