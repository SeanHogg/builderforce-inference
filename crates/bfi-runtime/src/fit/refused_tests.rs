//! The headers a load refuses get no estimate, and the same reason.

use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::writer::write_gguf;
use bfi_gguf::{GgufFile, MetaValue};

use super::*;

/// A one-block model's keys: all a load requires, of either architecture.
const KEYS: [(&str, u64); 12] = [
    ("block_count", 4),
    ("embedding_length", 64),
    ("feed_forward_length", 128),
    ("context_length", 4096),
    ("attention.head_count", 4),
    ("attention.key_length", 8),
    ("rope.dimension_count", 8),
    ("ssm.group_count", 2),
    ("ssm.time_step_rank", 4),
    ("ssm.state_size", 8),
    ("ssm.conv_kernel", 4),
    ("ssm.inner_size", 32),
];

/// [`KEYS`] of `arch` with `change` in them (`None` leaves the key out), as a file.
fn gguf(arch: &str, change: &[(&str, Option<u64>)]) -> Vec<u8> {
    let mut keys: BTreeMap<&str, Option<u64>> = KEYS.map(|(key, v)| (key, Some(v))).into();
    keys.extend(change.iter().copied());
    let mut meta: BTreeMap<_, _> = keys.into_iter().filter_map(|(key, v)| Some((format!("{arch}.{key}"), MetaValue::U64(v?)))).collect();
    meta.insert("general.architecture".into(), MetaValue::String(arch.into()));
    write_gguf(&meta, &[]).unwrap()
}

fn fit_of(gguf: &[u8]) -> Result<FitReport> {
    FitReport::from_header(&ModelHeader::from_bytes(gguf).unwrap(), 1024, 1 << 40, "cpu")
}

/// Why the fit refuses, which is why the load does.
fn refusal(arch: &str, change: &[(&str, Option<u64>)]) -> String {
    let gguf = gguf(arch, change);
    let why = fit_of(&gguf).expect_err(&format!("{arch} {change:?}")).to_string();
    let file = GgufFile::from_bytes("toy.gguf", gguf).unwrap();
    let load = bfi_models::load_model(&file, Arc::new(CpuBackend)).err().expect("the load refuses it too");
    assert!(format!("{load:#}").contains(&why), "{load:#}\n{why}");
    why
}

#[test]
fn regression_a_header_the_loader_refuses_gets_no_estimate() {
    for arch in ["qwen3", "qwen35", "llama", "gemma3", "phi3"] {
        assert!(fit_of(&gguf(arch, &[])).unwrap().fits, "{arch}");
        // regression: a missing count was read as zero layers, a missing width as no
        // activations: either fit anywhere.
        for key in ["block_count", "embedding_length", "feed_forward_length", "context_length", "attention.head_count"] {
            assert_eq!(refusal(arch, &[(key, None)]), format!("missing GGUF metadata {arch}.{key}"));
        }
        // regression: a list of one entry per block was made for any count. A million is far
        // over the bound, and only 1 MB if the check is ever lost.
        let absurd = refusal(arch, &[("block_count", Some(1_000_000))]);
        assert!(absurd.starts_with(&format!("{arch}: block_count 1000000 ")), "{absurd}");
        // regression: these were multiplied unchecked.
        for key in ["attention.head_count", "attention.key_length"] {
            assert!(refusal(arch, &[(key, Some(1 << 40))]).contains("are wider than"));
        }
        assert!(refusal(arch, &[("context_length", Some((1 << 30) + 1))]).contains("context_length"));
    }
}

#[test]
fn regression_what_one_architecture_refuses_is_refused_for_it() {
    for arch in ["qwen3", "llama", "gemma3", "phi3"] {
        assert!(refusal(arch, &[("expert_count", Some(8))]).contains("expert_count=8"));
    }
    assert!(refusal("qwen35", &[("nextn_predict_layers", Some(4))]).contains("every block is an MTP block"));
    for key in ["ssm.group_count", "ssm.time_step_rank", "ssm.state_size", "ssm.conv_kernel", "ssm.inner_size"] {
        assert_eq!(refusal("qwen35", &[(key, None)]), format!("missing GGUF metadata qwen35.{key}"));
    }
    assert!(refusal("qwen35", &[("ssm.state_size", Some(1 << 40))]).contains("values a layer"));
    assert!(refusal("not_a_model", &[]).starts_with("unsupported architecture 'not_a_model'"));
}

#[test]
fn regression_the_head_width_is_the_one_the_loader_reads() {
    // regression: `attention.head_dim`, which the loader ignores, came before `key_length`.
    let width = |key_length| {
        let gguf = gguf("qwen3", &[("attention.head_dim", Some(99)), ("attention.key_length", key_length)]);
        FitShape::from_header(&ModelHeader::from_bytes(&gguf).unwrap(), 1).unwrap().head_dim
    };
    assert_eq!(width(None), 16, "embedding_length / head_count");
    assert_eq!(width(Some(8)), 8);
}
