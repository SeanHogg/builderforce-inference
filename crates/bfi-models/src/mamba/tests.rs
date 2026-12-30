use bfi_core::CpuBackend;
use bfi_gguf::writer::write_gguf;
use bfi_gguf::{lookup_type, MetaValue, TYPE_F16};

use super::*;
use crate::{check_header, load_model, sequence_shape};

#[path = "fixture.rs"]
mod fixture;

fn file(untied: bool) -> GgufFile {
    let (meta, tensors) = fixture::parts(untied);
    GgufFile::from_bytes("mamba.gguf", write_gguf(&meta, &tensors).unwrap()).unwrap()
}

#[test]
fn regression_mamba_tied_and_separate_heads_resume_exact_recurrent_snapshots() {
    let mut results = vec![];
    for untied in [false, true] {
        let gguf = file(untied);
        let shape = sequence_shape(gguf.header()).unwrap();
        assert_eq!((shape.kv.n_layer, shape.recurrent_bytes), (0, 128));
        let m = load_model(&gguf, Arc::new(CpuBackend)).unwrap();
        assert_eq!((m.architecture(), m.n_embd(), m.n_vocab(), m.n_ctx()), ("mamba", 4, 8, 64));
        let mut full = m.new_state(64).unwrap();
        let logits = m.forward(&[1, 3, 4, 2], &[0, 1, 2, 3], &mut full).unwrap().values;
        assert!(logits.len() == 8 && logits.iter().all(|x| x.is_finite()));
        let mut state = m.new_state(64).unwrap();
        assert!(!state.is_rewindable());
        m.forward(&[1, 3], &[0, 1], &mut state).unwrap();
        let checkpoint = state.checkpoint().unwrap();
        m.forward(&[0], &[2], &mut state).unwrap();
        assert_eq!(state.roll_back(checkpoint, 2).unwrap(), 2);
        m.forward(&[4], &[2], &mut state).unwrap();
        let resumed = m.forward(&[2], &[3], &mut state).unwrap().values;
        for (a, b) in logits.iter().zip(resumed) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        results.push(logits);
    }
    assert_ne!(results[0], results[1], "an explicit head must be used");
}

#[test]
fn regression_mamba_refuses_unsupported_variants_and_unbounded_state() {
    let gguf = file(false);
    for (key, value) in [
        ("ssm.dt_b_c_rms", MetaValue::Bool(true)),
        ("ssm.conv_kernel", MetaValue::U32(0)),
        ("ssm.time_step_rank", MetaValue::U64(u64::MAX)),
        ("block_count", MetaValue::U32(513)),
        ("attention.layer_norm_rms_epsilon", MetaValue::F32(f32::NAN)),
    ] {
        let mut h = gguf.header().clone();
        h.metadata.insert(format!("mamba.{key}"), value);
        assert!(check_header(&h).is_err(), "{key}");
    }
    let mut h = gguf.header().clone();
    for key in ["inner_size", "state_size"] {
        h.metadata.insert(format!("mamba.ssm.{key}"), MetaValue::U32(1 << 20));
    }
    assert!(check_header(&h).unwrap_err().to_string().contains("state"));
}

#[test]
fn regression_mamba_checks_every_tensor_at_load_including_direct_f32_inputs() {
    let gguf = file(true);
    for i in 0..gguf.header().tensors.len() {
        let mut h = gguf.header().clone();
        h.tensors[i].dims[0] += 1;
        assert!(check_header(&h).is_err(), "{}", h.tensors[i].name);
    }
    for name in ["blk.0.ssm_a", "blk.0.ssm_conv1d.weight"] {
        let (meta, mut tensors) = fixture::parts(false);
        let t = tensors.iter_mut().find(|t| t.name == name).unwrap();
        t.ty = lookup_type(TYPE_F16).unwrap();
        t.data.truncate(t.data.len() / 2);
        let file = GgufFile::from_bytes("bad.gguf", write_gguf(&meta, &tensors).unwrap()).unwrap();
        let err = load_model(&file, Arc::new(CpuBackend)).err().unwrap();
        assert!(err.to_string().contains(name), "{err}");
    }
}
