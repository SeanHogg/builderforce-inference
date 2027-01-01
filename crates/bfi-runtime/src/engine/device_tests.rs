//! The device report and usage of an engine on the CPU, and what a model that declares a
//! device's limits changes, on the toy `Model` of `decode_tests`.

use bfi_core::DeviceKind;
use bfi_gguf::writer::write_gguf;
use bfi_models::{Logits, Rewind, SeqState, StateCaps, StateLayout};

use super::*;
use crate::engine::decode_tests::{engine, greedy, Toy};
use crate::engine::SpecLookup;

/// The toy as a GPU model declares itself: one sequence, no batched verify.
struct OnDevice(Toy);

impl Model for OnDevice {
    fn architecture(&self) -> &'static str {
        self.0.architecture()
    }
    fn n_layer(&self) -> usize {
        self.0.n_layer()
    }
    fn n_embd(&self) -> usize {
        self.0.n_embd()
    }
    fn n_vocab(&self) -> usize {
        self.0.n_vocab()
    }
    fn n_ctx(&self) -> usize {
        self.0.n_ctx()
    }
    fn n_head(&self) -> usize {
        self.0.n_head()
    }
    fn n_head_kv(&self) -> usize {
        self.0.n_head_kv()
    }
    fn head_dim(&self) -> usize {
        self.0.head_dim()
    }
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<Logits> {
        self.0.forward(tokens, pos, state)
    }
    fn state_layout(&self) -> StateLayout {
        self.0.state_layout()
    }
    fn state_caps(&self) -> StateCaps {
        StateCaps { rewind: Rewind::InPlace, snapshot: Snapshot::Device }
    }
    fn max_states(&self) -> usize {
        1
    }
    fn batched_verify(&self) -> bool {
        false
    }
}

fn on_device() -> Engine {
    Engine { model: Box::new(OnDevice(Toy { recurrent: false, noise: 0 })), ..engine(false, None) }
}

fn header() -> ModelHeader {
    ModelHeader::from_bytes(&write_gguf(&Default::default(), &[]).unwrap()).unwrap()
}

fn reasons(model: &dyn Model, options: &EngineOptions) -> Vec<(&'static str, Option<String>)> {
    let states = features(model, &header(), options);
    assert!(states.iter().all(|f| f.on == f.reason.is_none()), "{states:?}");
    states.into_iter().map(|f| (f.name, f.reason)).collect()
}

#[test]
fn a_report_says_why_each_feature_is_off() {
    let toy = Toy { recurrent: false, noise: 0 };
    let asked = EngineOptions { spec_lookup: Some(SpecLookup::default()), prefix_cache_bytes: 0, ..EngineOptions::default() };
    let cpu = reasons(&toy, &asked);
    assert_eq!(cpu[0], ("speculation", None));
    assert_eq!(cpu[1], ("prefix_cache", Some("its budget is 0 bytes".into())));
    assert_eq!(cpu[2], ("embeddings", Some("architecture 'toy' has no embedding pass".into())));

    let plain = EngineOptions::default();
    assert_eq!(reasons(&toy, &plain)[0].1.as_deref(), Some("not asked for"));
    let gpu = reasons(&OnDevice(toy), &plain);
    assert_eq!(gpu[0].1.as_deref(), Some(NO_BATCHED_VERIFY));
    assert_eq!(gpu[1], ("prefix_cache", None));
    assert!(gpu[2].1.as_ref().is_some_and(|why| why.contains("on the GPU")), "{gpu:?}");
}

#[test]
fn regression_a_feature_nobody_asked_for_is_marked_so() {
    // regression: a log said "speculation off: not asked for" at every load.
    let toy = Toy { recurrent: false, noise: 0 };
    let asked = |options: &EngineOptions, header: &ModelHeader| {
        features(&toy, header, options).into_iter().map(|f| f.asked).collect::<Vec<_>>()
    };
    assert_eq!(asked(&EngineOptions { prefix_cache_bytes: 0, ..EngineOptions::default() }, &header()), [false; 3]);
    let both = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..EngineOptions::default() };
    assert_eq!(asked(&both, &header()), [true, true, false]);
    let mut pooled = header();
    pooled.metadata.insert("general.architecture".into(), bfi_gguf::MetaValue::String("toy".into()));
    pooled.metadata.insert("toy.pooling_type".into(), bfi_gguf::MetaValue::U32(3));
    assert_eq!(asked(&both, &pooled), [true, true, true]);
}

#[test]
fn a_model_on_the_cpu_is_never_loaded_again_for_its_device() {
    let mut e = engine(false, None);
    e.generate("bcdeb", greedy(4)).unwrap();
    assert!(!e.outlived_its_gpu());
}

#[cfg(not(feature = "webgpu"))]
#[test]
fn fastest_is_the_cpu_in_a_build_without_the_gpu_engine_and_says_so() {
    let file = GgufFile::from_bytes("toy.gguf", toy::gguf()).unwrap();
    let report = place(&file, DeviceChoice::Fastest, None, &EngineOptions::default()).unwrap().placement.report;
    assert_eq!((report.device.as_str(), report.reason.as_deref()), ("cpu", Some("this build has no GPU engine")));
}

#[test]
fn a_toggled_lookup_is_in_the_report() {
    let mut e = engine(false, None);
    e.placement.report.features = features(e.model.as_ref(), &header(), &e.options);
    let on = |e: &Engine| e.device_report().features[0].on;
    assert!(!on(&e));
    e.set_spec_lookup(Some(SpecLookup::default())).unwrap();
    assert!(on(&e));
    e.set_spec_lookup(None).unwrap();
    assert!(!on(&e));
}

#[test]
fn a_model_without_a_batched_verify_refuses_the_lookup() {
    let mut e = on_device();
    let refused = e.set_spec_lookup(Some(SpecLookup::default())).unwrap_err().to_string();
    assert!(refused.contains(NO_BATCHED_VERIFY), "{refused}");
    assert!(e.options.spec_lookup.is_none());
    e.set_spec_lookup(None).unwrap();
}

#[test]
fn disabling_metering_preserves_output_and_clears_prior_usage() {
    let mut e = engine(false, None);
    let expected = e.generate("bcdeb", greedy(4)).unwrap();
    e.set_device_metering(false);
    assert_eq!(e.generate("bcdeb", greedy(4)).unwrap(), expected);
    assert_eq!(e.last_device_usage(), DeviceUsage { gpu_busy_ms: None, gpu_peak_bytes: None });
    e.set_device_metering(true);
    assert_eq!(e.generate("bcdeb", greedy(4)).unwrap(), expected);
}

#[test]
fn the_cpu_measures_nothing_and_says_so() {
    let mut e = engine(false, None);
    e.generate("bcdeb", greedy(4)).unwrap();
    assert_eq!(e.last_device_usage(), DeviceUsage { gpu_busy_ms: None, gpu_peak_bytes: None });
    assert_eq!(e.device_report().device, e.device());
}

#[test]
fn a_model_of_one_sequence_answers_a_batch_one_prompt_at_a_time() {
    let prompts = ["bcdeb", "cdebc", "bcdeb"];
    let mut together = engine(false, None);
    let want = together.generate_batch(&prompts, greedy(6)).unwrap();
    let mut in_turn = on_device();
    assert_eq!(in_turn.generate_batch(&prompts, greedy(6)).unwrap(), want);
    assert_eq!(in_turn.last_batch_decode_steps(), 3 * together.last_batch_decode_steps());
    assert_eq!(in_turn.last_generated_tokens(), together.last_generated_tokens());
}

#[test]
fn speculation_asked_for_on_a_resident_gpu_fails_before_anything_is_loaded() {
    let file = GgufFile::from_bytes("empty.gguf", write_gguf(&Default::default(), &[]).unwrap()).unwrap();
    let options = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..EngineOptions::default() };
    let refused = place(&file, DeviceChoice::Resident(DeviceKind::Vulkan), None, &options).err().unwrap().to_string();
    assert!(refused.contains("vulkan") && refused.contains(NO_BATCHED_VERIFY), "{refused}");
    // An empty file is refused on the GPU too, not run on the CPU.
    assert!(place(&file, DeviceChoice::Resident(DeviceKind::Vulkan), None, &EngineOptions::default()).is_err());
    assert!(place(&file, DeviceChoice::Host(Box::new(CpuBackend)), None, &EngineOptions::default()).is_err());
}
