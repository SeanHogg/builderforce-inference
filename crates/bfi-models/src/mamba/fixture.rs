//! A tiny Mamba-1 file shared by the loader and the native memory estimate tests.
use std::collections::BTreeMap;

use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{le_bytes_of, lookup_type, MetaValue, TYPE_F32};

pub fn parts(untied: bool) -> (BTreeMap<String, MetaValue>, Vec<TensorWrite>) {
    let mut meta: BTreeMap<_, _> = [
        ("block_count", 1), ("embedding_length", 4), ("context_length", 64),
        ("ssm.inner_size", 8), ("ssm.conv_kernel", 3), ("ssm.state_size", 2), ("ssm.time_step_rank", 2),
    ].map(|(k, n)| (format!("mamba.{k}"), MetaValue::U32(n))).into();
    meta.insert("general.architecture".into(), MetaValue::String("mamba".into()));
    meta.insert("mamba.attention.layer_norm_rms_epsilon".into(), MetaValue::F32(1e-5));
    let mut tensors = Vec::new();
    let mut put = |name: &str, dims: &[u64]| {
        let n = dims.iter().product::<u64>() as usize;
        let seed = tensors.len();
        let data: Vec<f32> = (0..n).map(|i| match name {
            "blk.0.ssm_a" => -0.5,
            "output_norm.weight" | "blk.0.attn_norm.weight" => 1.0,
            _ => ((i * 7 + seed * 11) % 31) as f32 / 30.0 - 0.5,
        }).collect();
        tensors.push(TensorWrite { name: name.into(), dims: dims.to_vec(), ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&data) });
    };
    put("token_embd.weight", &[4, 8]);
    put("output_norm.weight", &[4]);
    put("blk.0.attn_norm.weight", &[4]);
    put("blk.0.ssm_in.weight", &[4, 16]);
    put("blk.0.ssm_conv1d.weight", &[3, 8]);
    put("blk.0.ssm_conv1d.bias", &[8]);
    put("blk.0.ssm_x.weight", &[8, 6]);
    put("blk.0.ssm_dt.weight", &[2, 8]);
    put("blk.0.ssm_dt.bias", &[8]);
    put("blk.0.ssm_a", &[2, 8]);
    put("blk.0.ssm_d", &[8]);
    put("blk.0.ssm_out.weight", &[8, 4]);
    if untied {
        put("output.weight", &[4, 8]);
    }
    (meta, tensors)
}
