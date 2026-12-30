//! The header's scaling keys into RoPE parameters, and the refusals, for every architecture.

use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::GgufFile;

use super::*;
use crate::arch::ArchReg;
use crate::family::registry::{GEMMA3, LLAMA, PHI3};
use crate::test_fixtures::norm;

/// A GGUF of `arch` with a stretched context of 32768, `extra` keys and `tensors`.
pub(crate) fn gguf(arch: &str, extra: &[(&str, MetaValue)], tensors: &[TensorWrite]) -> GgufFile {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".to_string(), MetaValue::String(arch.into()));
    let sizes = [
        ("block_count", 2),
        ("embedding_length", 256),
        ("feed_forward_length", 512),
        ("context_length", 32_768),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 128),
    ];
    meta.extend(sizes.map(|(k, v)| (format!("{arch}.{k}"), MetaValue::U32(v))));
    meta.extend(extra.iter().map(|(k, v)| (format!("{arch}.{k}"), v.clone())));
    GgufFile::from_bytes("scaled.gguf", write_gguf(&meta, tensors).unwrap()).unwrap()
}

fn scaling(extra: &[(&str, MetaValue)]) -> anyhow::Result<RopeScaling> {
    RopeScaling::parse(gguf("qwen3", extra, &[]).header(), "qwen3", 32_768)
}

fn name(s: &str) -> MetaValue {
    MetaValue::String(s.into())
}

/// The scaling keys of the published Bonsai 1.7B and 4B files.
pub(crate) fn bonsai() -> Vec<(&'static str, MetaValue)> {
    vec![
        ("rope.scaling.type", name("yarn")),
        ("rope.scaling.factor", MetaValue::F32(4.0)),
        ("rope.scaling.original_context_length", MetaValue::U32(8192)),
    ]
}

const UNSCALED: RopeScaling =
    RopeScaling { freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0, original_ctx: 32_768 };

/// Every registered architecture's refusal of a file with `extra` and `tensors`.
fn refusals(extra: &[(&str, MetaValue)], tensors: &[TensorWrite]) -> Vec<(&'static str, String)> {
    let archs = inventory::iter::<ArchReg>().map(|r| r.0.name());
    archs
        .map(|arch| {
            let err = crate::load_model(&gguf(arch, extra, tensors), Arc::new(CpuBackend)).err();
            (arch, format!("{:#}", err.expect("no weights: it cannot load")))
        })
        .collect()
}

#[test]
fn regression_a_qwen3_yarn_header_gives_yarn_parameters() {
    // regression: qwen3 never read the scaling keys: Bonsai 1.7B ran with a scale of 1.
    let mut keys = bonsai();
    keys.push(("rope.freq_base", MetaValue::F32(1_000_000.0)));
    let cfg = crate::qwen3::dense_config(gguf("qwen3", &keys, &[]).header()).unwrap();
    let want = RopeScaling { freq_scale: 0.25, ext_factor: 1.0, original_ctx: 8192, ..UNSCALED };
    assert_eq!(cfg.rope_scaling, want);
    assert_eq!(cfg.n_ctx, 32_768, "the stretched context is the one served");

    let rope = cfg.rope_params(cfg.rope_freq_base, true);
    assert_eq!((rope.n_ctx, rope.freq_base, rope.n_rot), (8192, 1_000_000.0, 128));
    // 0.1 · ln 4 + 1.
    assert!((rope.magnitude() - 1.138_629_4).abs() < 1e-6, "{}", rope.magnitude());
    // Pair 0 turns once per 2π positions, over 32 times in 8192: kept. The last pair turns
    // 1e6^(-63/64) / 2π · 8192 = 0.0016 times: a quarter of its trained frequency.
    let inv = rope.pairs(128).inv_freq();
    assert_eq!(inv[0], 1.0);
    let last = 1e6f64.powf(-63.0 / 64.0) / 4.0;
    assert!((inv[63] as f64 / last - 1.0).abs() < 2e-6, "{} != {last}", inv[63]);
}

#[test]
fn regression_every_architecture_reads_the_same_scaling() {
    // regression: qwen3 and qwen35 skipped the check the dense families had.
    let want = RopeScaling { freq_scale: 0.25, ext_factor: 1.0, original_ctx: 8192, ..UNSCALED };
    for family in [&LLAMA, &GEMMA3, &PHI3] {
        assert_eq!(family.parse(gguf(family.name, &bonsai(), &[]).header()).unwrap().base.rope_scaling, want, "{}", family.name);
    }
    for arch in ["qwen3", "qwen35"] {
        let cfg = crate::qwen3::parse_attention_config(gguf(arch, &bonsai(), &[]).header(), arch).unwrap();
        assert_eq!(cfg.rope_scaling, want, "{arch}");
    }
}

#[test]
fn regression_a_scaling_that_is_not_implemented_is_refused_by_every_architecture() {
    // regression: qwen3 and qwen35 ran a longrope file unscaled.
    for kind in ["longrope", "llama3", "dynamic"] {
        let all = refusals(&[("rope.scaling.type", name(kind))], &[]);
        assert!(all.len() >= 5, "{all:?}");
        for (arch, err) in all {
            assert!(err.contains(&format!("rope scaling '{kind}' is not implemented")), "{arch}: {err}");
        }
    }
    for key in ["rope.scaling.alpha", "rope.scaling.yarn_log_multiplier", "rope.scaling.yarn_truncate"] {
        for (arch, err) in refusals(&[(key, MetaValue::F32(1.0))], &[]) {
            if arch == "deepseek2" && key.ends_with("yarn_log_multiplier") {
                assert!(!err.contains(key), "its attention reads it: {err}");
                continue;
            }
            assert!(err.contains(&format!("{arch}.{key} = F32(1.0) is not implemented")), "{arch}: {err}");
        }
    }
    for tensor in FACTOR_TENSORS {
        for (arch, err) in refusals(&[], &[norm(tensor, 64, 1)]) {
            assert!(err.contains(tensor), "{arch}: {err}");
        }
    }
}

#[test]
fn a_log_multiplier_moves_yarns_magnitude_from_the_rotation_to_the_scores() {
    let ln4 = 4f32.ln();
    let read = |keys: &[(&str, MetaValue)]| {
        let file = gguf("deepseek2", keys, &[]);
        let scaling = RopeScaling::parse(file.header(), "deepseek2", 32_768).unwrap();
        let magnitude = scaling.params(10_000.0, 64, 64, false).magnitude();
        (magnitude, scaling.score_magnitude(log_multiplier(file.header(), "deepseek2").unwrap()))
    };
    let near = |got: (f32, f32), want: (f32, f32)| {
        assert!((got.0 - want.0).abs() < 1e-5 && (got.1 - want.1).abs() < 1e-5, "{got:?} != {want:?}");
    };
    // The converter writes a tenth of DeepSeek's `mscale_all_dim`: 0.707 for V2, 1 for V3.
    for (written, multiplier) in [(0.0707, 0.707), (0.1, 1.0)] {
        let mut keys = bonsai();
        keys.push(("rope.scaling.yarn_log_multiplier", MetaValue::F32(written)));
        near(read(&keys), (1.0, 1.0 + 0.1 * multiplier * ln4));
        keys.push(("rope.scaling.attn_factor", MetaValue::F32(1.5)));
        near(read(&keys), (1.5, 1.5 * (1.0 + 0.1 * multiplier * ln4)));
    }
    let own = 1.0 + 0.1 * ln4;
    near(read(&bonsai()), (own, own));
    near(read(&[]), (1.0, 1.0));
    // Linear: the rotation has no magnitude of its own to take back, the scores have both.
    let linear = [("rope.scaling.factor", MetaValue::F32(4.0)), ("rope.scaling.yarn_log_multiplier", MetaValue::F32(0.1))];
    near(read(&linear), (1.0, own * own));
}

#[test]
fn regression_a_malformed_scaling_key_is_refused_not_skipped() {
    // regression: a value of another type read as an absent key.
    let yarn = |key, value| {
        let mut keys = bonsai();
        keys.push((key, value));
        scaling(&keys)
    };
    assert!(scaling(&[("rope.scaling.type", MetaValue::U32(2))]).is_err());
    assert!(scaling(&[("rope.scaling.factor", name("4"))]).is_err());
    assert!(scaling(&[("rope.scaling.factor", MetaValue::F32(-4.0))]).is_err());
    assert!(scaling(&[("rope.scaling.factor", MetaValue::F32(f32::NAN))]).is_err());
    assert!(yarn("rope.scaling.original_context_length", MetaValue::F32(8192.0)).is_err());
    assert!(yarn("rope.scaling.yarn_beta_fast", MetaValue::F32(0.0)).is_err());
    assert!(yarn("rope.scaling.yarn_attn_factor", name("x")).is_err(), "checked though YaRN replaces it");
    assert!(yarn("rope.scaling.finetuned", name("x")).is_err());
    assert!(yarn("rope.scaling.factor", MetaValue::F32(0.5)).is_err());
    assert!(yarn("rope.freq_base", MetaValue::F32(1.0)).is_err(), "its logarithm divides");
}

#[test]
fn a_header_without_scaling_keys_gives_the_unchanged_parameters() {
    assert_eq!(scaling(&[]).unwrap(), UNSCALED);
    let rope = scaling(&[]).unwrap().params(10_000.0, 128, 64, false);
    let got = (rope.freq_scale, rope.ext_factor, rope.attn_factor, rope.magnitude(), rope.n_dims, rope.n_rot, rope.neox);
    assert_eq!(got, (1.0, 0.0, 1.0, 1.0, 128, 64, false));
}

#[test]
fn the_other_keys_and_their_defaults() {
    let linear = RopeScaling { freq_scale: 0.125, ..UNSCALED };
    let eight = ("rope.scaling.factor", MetaValue::F32(8.0));
    assert_eq!(scaling(std::slice::from_ref(&eight)).unwrap(), linear, "no type is linear");
    assert_eq!(scaling(&[("rope.scaling.type", name("linear")), eight.clone()]).unwrap(), linear);
    assert_eq!(scaling(&[("rope.scale_linear", MetaValue::F32(8.0))]).unwrap(), linear, "the older key");
    assert_eq!(scaling(&[("rope.scaling.type", name("none")), eight]).unwrap(), UNSCALED);
    assert_eq!(scaling(&[("rope.scaling.factor", MetaValue::F32(0.0))]).unwrap(), UNSCALED);
    assert_eq!(scaling(&[("rope.scaling.finetuned", MetaValue::Bool(true))]).unwrap(), UNSCALED);

    let mut keys = bonsai();
    keys.extend([
        ("rope.scaling.attn_factor", MetaValue::F32(1.5)),
        ("rope.scaling.yarn_attn_factor", MetaValue::F32(3.0)),
        ("rope.scaling.yarn_ext_factor", MetaValue::F32(0.5)),
        ("rope.scaling.yarn_beta_fast", MetaValue::F32(16.0)),
        ("rope.scaling.yarn_beta_slow", MetaValue::F32(2.0)),
        ("rope.scaling.original_context_length", MetaValue::U32(0)),
    ]);
    // YaRN's own magnitude replaces yarn_attn_factor; an original context of 0 is unset.
    let want = RopeScaling {
        freq_scale: 0.25,
        ext_factor: 0.5,
        attn_factor: 1.5,
        beta_fast: 16.0,
        beta_slow: 2.0,
        original_ctx: 32_768,
    };
    assert_eq!(scaling(&keys).unwrap(), want);
    // Without YaRN it applies.
    assert_eq!(scaling(&[("rope.scaling.yarn_attn_factor", MetaValue::F32(3.0))]).unwrap().attn_factor, 3.0);
}

#[test]
fn a_key_that_asks_for_what_is_computed_anyway_is_accepted() {
    let plain = scaling(&bonsai()).unwrap();
    for (key, value) in [
        ("rope.scaling.yarn_truncate", MetaValue::Bool(true)),
        ("rope.scaling.alpha", MetaValue::F32(0.0)),
        ("rope.scaling.yarn_log_multiplier", MetaValue::F32(0.0)),
    ] {
        let mut keys = bonsai();
        keys.push((key, value));
        assert_eq!(scaling(&keys).unwrap(), plain, "{key}");
    }
    assert!(scaling(&[("rope.scaling.yarn_truncate", MetaValue::Bool(false))]).is_err());
    assert!(scaling(&[("rope.scaling.yarn_beta_fast", MetaValue::F32(0.0))]).is_ok(), "unused without YaRN");
}

#[test]
fn regression_an_unscaled_model_saved_by_llama_cpp_loads_unscaled() {
    // regression: its saver writes every key it knows, a yarn_log_multiplier of 0 among
    // them, which was refused as a key that is not implemented.
    let saved = |kind| {
        scaling(&[
            ("rope.scaling.type", name(kind)),
            ("rope.scaling.factor", MetaValue::F32(0.0)),
            ("rope.scaling.attn_factor", MetaValue::F32(1.0)),
            ("rope.scaling.original_context_length", MetaValue::U32(32_768)),
            ("rope.scaling.finetuned", MetaValue::Bool(false)),
            ("rope.scaling.yarn_log_multiplier", MetaValue::F32(0.0)),
            ("rope.scaling.yarn_ext_factor", MetaValue::F32(-1.0)),
            ("rope.scaling.yarn_attn_factor", MetaValue::F32(1.0)),
            ("rope.scaling.yarn_beta_fast", MetaValue::F32(32.0)),
            ("rope.scaling.yarn_beta_slow", MetaValue::F32(1.0)),
        ])
    };
    assert_eq!(saved("linear").unwrap(), UNSCALED);
    assert_eq!(saved("none").unwrap(), UNSCALED);
}

#[test]
fn a_layer_that_keeps_its_context_is_not_stretched() {
    let mut keys = bonsai();
    keys.push(("attention.sliding_window", MetaValue::U32(512)));
    let cfg = GEMMA3.parse(gguf("gemma3", &keys, &[]).header()).unwrap();
    let local = cfg.rope(&GEMMA3, 0);
    let plain = UNSCALED.params(10_000.0, 128, 128, true);
    for (a, b) in local.pairs(128).inv_freq().iter().zip(plain.pairs(128).inv_freq()) {
        assert!((a / b - 1.0).abs() < 1e-6, "{a} != {b}");
    }
    assert_eq!(local.magnitude(), 1.0);
}
