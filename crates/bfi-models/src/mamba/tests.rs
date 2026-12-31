use bfi_core::CpuBackend;
use bfi_gguf::writer::write_gguf;
use bfi_gguf::{lookup_type, MetaValue, TYPE_F16};

use super::*;
use crate::stream_loader::streamed;
use crate::{check_header, load_model, sequence_shape, StreamLoader};

fn file(untied: bool) -> GgufFile {
    let (meta, tensors) = fixture::parts(untied);
    GgufFile::from_bytes("mamba.gguf", write_gguf(&meta, &tensors).unwrap()).unwrap()
}

fn exact(expected: &[f32], actual: &[f32], field: &str, row: usize) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert!(a.is_finite(), "{field} {row}[{i}]");
        assert_eq!(a.to_bits(), b.to_bits(), "{field} {row}[{i}]: {a} vs {b}");
    }
}

fn exact_state(m: &dyn Model, expected: &SeqState, actual: &SeqState) {
    assert_eq!(expected.n, actual.n);
    let a = &expected.host().unwrap().recurrent;
    let b = &actual.host().unwrap().recurrent;
    assert_eq!((a.len(), b.len()), (m.n_layer(), m.n_layer()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let x = x.as_ref().unwrap().as_f32().unwrap();
        let y = y.as_ref().unwrap().as_f32().unwrap();
        assert!(!x.is_empty());
        exact(x, y, "state layer", i);
    }
}

fn exact_splits(m: &dyn Model) -> Vec<f32> {
    let ids = [1, 3, 4, 2, 7, 6, 0, 2, 1];
    let pos = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let mut single = m.new_state(64).unwrap();
    assert!(!single.is_rewindable());
    let mut rows = Vec::new();
    for (&id, &p) in ids.iter().zip(&pos) {
        let row = m.forward(&[id], &[p], &mut single).unwrap();
        assert_eq!(row.n_vocab(), m.n_vocab());
        rows.push(row.values);
    }
    assert_eq!(single.n, ids.len());
    for (split, restore) in [(ids.len(), false), (4, false), (4, true)] {
        let mut state = m.new_state(64).unwrap();
        let mut out = m.forward_each(&ids[..split], &pos[..split], &mut state).unwrap();
        if restore {
            let checkpoint = state.checkpoint().unwrap();
            m.forward(&[0], &[pos[split]], &mut state).unwrap();
            assert_eq!(state.roll_back(checkpoint, split).unwrap(), split);
        }
        if split < ids.len() {
            out.extend(m.forward_each(&ids[split..], &pos[split..], &mut state).unwrap());
        }
        assert_eq!(out.len(), rows.len());
        for (i, (expected, actual)) in rows.iter().zip(out).enumerate() {
            exact(expected, &actual.values, "logits", i);
        }
        exact_state(m, &single, &state);
    }
    let mut last = m.new_state(64).unwrap();
    let logits = m.forward(&ids, &pos, &mut last).unwrap().values;
    exact(rows.last().unwrap(), &logits, "last logits", ids.len() - 1);
    exact_state(m, &single, &last);
    logits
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
        results.push(exact_splits(m.as_ref()));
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
        assert!(StreamLoader::new(Arc::new(CpuBackend), &h).is_err(), "{key}");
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
        assert!(StreamLoader::new(Arc::new(CpuBackend), &h).is_err(), "{}", h.tensors[i].name);
    }
    for name in ["blk.0.ssm_a", "blk.0.ssm_conv1d.weight"] {
        let (meta, mut tensors) = fixture::parts(false);
        let t = tensors.iter_mut().find(|t| t.name == name).unwrap();
        t.ty = lookup_type(TYPE_F16).unwrap();
        t.data.truncate(t.data.len() / 2);
        let file = GgufFile::from_bytes("bad.gguf", write_gguf(&meta, &tensors).unwrap()).unwrap();
        assert!(StreamLoader::new(Arc::new(CpuBackend), file.header()).is_err(), "{name}");
        let err = load_model(&file, Arc::new(CpuBackend)).err().unwrap();
        assert!(format!("{err:#}").contains(&format!("{name} requires F32")), "{err:#}");
    }
}

fn compare_stream(file: &GgufFile, bytes: &[u8], chunk: usize) {
    let loader = streamed(bytes, chunk);
    let shape = sequence_shape(file.header()).unwrap();
    assert_eq!(loader.sequence_shape(), shape);
    assert_eq!(shape.cpu_served_context(shape.recurrent_bytes, DType::Q8_0), shape.kv.trained_ctx);
    assert_eq!(shape.cpu_served_context(shape.recurrent_bytes - 1, DType::F32), 0);
    let mut s = loader.finish(9, DType::Q8_0).unwrap();
    assert_eq!((s.architecture(), s.n_ctx()), ("mamba", 9));
    let m = load_model(file, Arc::new(CpuBackend)).unwrap();
    let ids = [1, 3, 4, 2, 7, 6, 0, 2, 1];
    let mut state = m.new_state(64).unwrap();
    let rows = m.forward_each(&ids, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &mut state).unwrap();
    let mut out = s.forward_each(&ids[..4]).unwrap();
    out.extend(s.forward_each(&ids[4..]).unwrap());
    assert_eq!(out.len(), rows.len());
    for (i, (expected, actual)) in rows.iter().zip(out).enumerate() {
        exact(&expected.values, &actual, "streamed logits", i);
    }
    exact_state(m.as_ref(), &state, s.state());
    assert!(s.forward(&[0]).is_err());
    s.rewind(4);
    assert_eq!(s.n_past(), 0);
    assert!(s.forward(&[s.n_vocab() as u32]).is_err());
    exact(&exact_splits(m.as_ref()), &s.forward(&ids).unwrap(), "restarted stream", 8);
    exact_state(m.as_ref(), &state, s.state());
}

#[test]
fn regression_mamba_streamed_headers_and_tensors() {
    for untied in [false, true] {
        let (meta, tensors) = fixture::parts(untied);
        let bytes = write_gguf(&meta, &tensors).unwrap();
        compare_stream(&file(untied), &bytes, 7);
    }
}

#[test]
fn regression_mamba_a_missing_untied_head_cannot_be_tied() {
    let (meta, tensors) = fixture::parts(true);
    let (stream, weights) = crate::test_fixtures::streamed_whole(&write_gguf(&meta, &tensors).unwrap());
    let mut loader = StreamLoader::new(Arc::new(CpuBackend), stream.header().unwrap()).unwrap();
    for t in weights.into_iter().filter(|t| t.info.name != "output.weight") {
        loader.accept(t).unwrap();
    }
    let err = loader.finish(64, DType::F32).err().unwrap();
    assert!(err.to_string().contains("output.weight"));
}

#[test]
#[ignore = "requires pinned Mamba-130M F16 GGUF"]
fn regression_real_mamba_stream_matches_file() {
    let path = std::env::var("MAMBA_GGUF").unwrap();
    let file = GgufFile::open(&path).unwrap();
    assert_eq!(sequence_shape(file.header()).unwrap().recurrent_bytes, 2_801_664);
    compare_stream(&file, &std::fs::read(path).unwrap(), 65_533);
}
