//! The dense families (llama, gemma3, phi3) through the registry, on toy GGUFs built from
//! the qwen3 toy ([`super::fixtures`]): tensor names, fused splits, norm / activation
//! variants, and the regression that the config-driven path IS qwen3's forward.

use super::*;
use bfi_gguf::writer::TensorWrite;

use crate::dense::Act;
use crate::family::{Family, Fused, SwaLayers};
use crate::test_recording::Recording;

/// qwen3's settings as a family entry (test-only: qwen3 keeps its own loader).
static QWEN3_LIKE: Family = Family {
    name: "qwen3",
    neox: true,
    act: Act::SwiGlu,
    qk_norm: true,
    post_norms: false,
    embed_scale: false,
    fused: Fused::None,
    swa: SwaLayers::None,
    default_rope_base: 1_000_000.0,
    swa_rope_base: 1_000_000.0,
    query_scale: crate::family::QueryScale::HeadDim,
};

/// llama with NEOX RoPE: phi3's settings without the fused tensors.
static UNFUSED_PHI3: Family = Family { name: "llama", fused: Fused::None, ..crate::family::registry::PHI3_FAMILY };

/// The qwen3 toy header renamed to `arch` (every `qwen3.*` key under `{arch}.*`).
fn toy_meta(arch: &str, n_layer: u32) -> BTreeMap<String, MetaValue> {
    qwen3_toy_meta(n_layer, 16)
        .into_iter()
        .map(|(k, v)| match k.strip_prefix("qwen3.") {
            Some(rest) => (format!("{arch}.{rest}"), v),
            None if k == "general.architecture" => (k, meta_str(arch)),
            None => (k, v),
        })
        .collect()
}

/// Embedding + output norm + every layer of the qwen3 toy (Q/K norms included), tied.
fn toy_tensors(n_layer: usize) -> Vec<TensorWrite> {
    let mut t = vec![f32_write("token_embd.weight", vec![8, 4], 0.02), ones_write("output_norm.weight", vec![8])];
    for i in 0..n_layer {
        t.extend(qwen3_dense_layer_f32(i, 16));
    }
    t
}

/// The layers' Q/K/V and gate/up written fused, as a Phi-3 GGUF stores them.
fn fused(tensors: Vec<TensorWrite>, n_layer: usize) -> Vec<TensorWrite> {
    let mut by_name: BTreeMap<String, TensorWrite> = tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut out = Vec::new();
    for i in 0..n_layer {
        let mut cat = |parts: &[&str], name: &str| {
            let parts: Vec<TensorWrite> = parts.iter().map(|p| by_name.remove(&format!("blk.{i}.{p}.weight")).unwrap()).collect();
            let rows: u64 = parts.iter().map(|p| p.dims[1]).sum();
            let data = parts.iter().flat_map(|p| p.data.clone()).collect();
            TensorWrite { name: format!("blk.{i}.{name}.weight"), dims: vec![parts[0].dims[0], rows], ty: parts[0].ty, data }
        };
        out.push(cat(&["attn_q", "attn_k", "attn_v"], "attn_qkv"));
        out.push(cat(&["ffn_gate", "ffn_up"], "ffn_up"));
    }
    out.extend(by_name.into_values());
    out
}

fn open(meta: &BTreeMap<String, MetaValue>, tensors: &[TensorWrite]) -> (tempfile::TempDir, bfi_gguf::GgufFile) {
    open_bytes(&write_gguf(meta, tensors).unwrap())
}

/// Prompt logits then one decode step's.
fn run(model: &dyn Model) -> (Vec<f32>, Vec<f32>) {
    let mut state = SeqState::allocate(&model.state_layout());
    let a = model.forward(&[1, 2, 0], &[0, 1, 2], &mut state).unwrap();
    let b = model.forward(&[3], &[3], &mut state).unwrap();
    (a.values, b.values)
}

fn load_as(family: &Family, file: &bfi_gguf::GgufFile) -> crate::dense_model::DenseModel {
    crate::dense_model::load(family, file, Arc::new(CpuBackend), None).unwrap()
}

fn load_err(meta: &BTreeMap<String, MetaValue>, tensors: &[TensorWrite]) -> String {
    let (_d, file) = open(meta, tensors);
    match load_model(&file, Arc::new(CpuBackend)) {
        Ok(_) => panic!("load accepted the file"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn qwen3_equals_the_family_path_bit_for_bit() {
    // The attention block (dense::LayerDims::attend) and FFN (ffn_with) are shared: qwen3
    // calls them with its Q/K norm and no window. Its logits equal the config-driven
    // decoder's with qwen3's settings, bit for bit.
    let bytes = synthetic_qwen3_two_layer();
    let (_d, file) = open_bytes(&bytes);
    let qwen3 = load_model(&file, Arc::new(CpuBackend)).unwrap();
    assert_eq!(qwen3.architecture(), "qwen3");
    let family = load_as(&QWEN3_LIKE, &file);
    assert_eq!(run(qwen3.as_ref()), run(&family));
}

/// The backend calls f30fc38's qwen3 forward made (before the family generalisation),
/// read from its `Qwen3Model::hidden`, `LayerDims::full_attention`, `DenseWeights::ffn`
/// and `decoder::norm_head`, for one forward of an `n_layer` model.
fn pre_family_qwen3_ops(n_layer: usize) -> Vec<&'static str> {
    let layer = [
        "rms_norm",         // attn_norm
        "matmul_many",      // Q, K, V
        "rms_norm",         // attn_q_norm
        "rms_norm",         // attn_k_norm
        "rope",             // Q
        "rope",             // K
        "kv_store",         // K
        "kv_store",         // V
        "attention_cached", // over the cache
        "matmul_add",       // x + wo·attn
        "rms_norm",         // ffn_norm
        "matmul_swiglu",    // gate, up
        "matmul_add",       // x + down·hidden
    ];
    let mut ops = vec!["get_rows"];
    (0..n_layer).for_each(|_| ops.extend(layer));
    ops.extend(["rms_norm", "matmul_q"]); // output_norm, lm_head
    ops
}

#[test]
fn regression_qwen3_layer_ops_call_the_backend_in_the_pre_family_order() {
    // regression: the shared attention/FFN gained a window, a Q scale, sandwich norms and
    // GeGLU. With qwen3's settings none of them may add, drop or reorder a backend call:
    // qwen3 and the family path must each make exactly f30fc38's calls, prompt and decode.
    let bytes = synthetic_qwen3_two_layer();
    let (_d, file) = open_bytes(&bytes);
    let rec = Arc::new(crate::test_recording::Recording::new());
    let qwen3 = load_model(&file, rec.clone()).unwrap();
    let family = crate::dense_model::load(&QWEN3_LIKE, &file, rec.clone(), None).unwrap();
    let want = pre_family_qwen3_ops(2);
    for model in [qwen3.as_ref(), &family as &dyn Model] {
        let mut state = SeqState::allocate(&model.state_layout());
        rec.take();
        model.forward(&[1, 2, 0], &[0, 1, 2], &mut state).unwrap();
        assert_eq!(rec.take(), want, "{} prompt", model.architecture());
        model.forward(&[3], &[3], &mut state).unwrap();
        assert_eq!(rec.take(), want, "{} decode", model.architecture());
    }
}

#[test]
fn regression_a_family_entry_need_not_be_static() {
    // regression: `load` took `&'static Family`, so `impl Architecture for Family` (whose
    // `&self` is not `'static`) did not compile. A family built on the stack loads.
    let local = Family { name: "llama", fused: Fused::None, ..crate::family::registry::PHI3_FAMILY };
    let (_d, file) = open(&toy_meta("llama", 2), &toy_tensors(2));
    assert_eq!(run(&load_as(&local, &file)), run(&load_as(&UNFUSED_PHI3, &file)));
}

/// The two-layer toy as each family stores it.
fn family_toys() -> [(&'static str, Vec<TensorWrite>); 3] {
    let gemma = {
        let mut t = toy_tensors(2);
        for i in 0..2 {
            t.push(ones_write(&format!("blk.{i}.post_attention_norm.weight"), vec![8]));
            t.push(ones_write(&format!("blk.{i}.post_ffw_norm.weight"), vec![8]));
        }
        t
    };
    [("llama", toy_tensors(2)), ("gemma3", gemma), ("phi3", fused(toy_tensors(2), 2))]
}

#[test]
fn every_family_loads_its_toy_and_decodes_finite_logits() {
    for (arch, tensors) in family_toys() {
        let (_d, file) = open(&toy_meta(arch, 2), &tensors);
        let model = load_model(&file, Arc::new(CpuBackend)).unwrap_or_else(|e| panic!("{arch}: {e:#}"));
        assert_eq!(model.architecture(), arch);
        assert_eq!((model.n_layer(), model.n_embd(), model.n_vocab(), model.head_dim()), (2, 8, 4, 4), "{arch}");
        let (a, b) = run(model.as_ref());
        assert!(a.iter().chain(&b).all(|v| v.is_finite()), "{arch}");
        assert_eq!(model.state_layout().n_recurrent, 0, "{arch}");
    }
}

#[test]
fn phi3_fused_qkv_and_gate_up_split_into_the_unfused_weights() {
    let meta = toy_meta("phi3", 2);
    let (_d, phi3) = open(&meta, &fused(toy_tensors(2), 2));
    let (_e, plain) = open(&toy_meta("llama", 2), &toy_tensors(2));
    assert_eq!(run(&load_as(&crate::family::registry::PHI3, &phi3)), run(&load_as(&UNFUSED_PHI3, &plain)));
}

#[test]
fn each_family_names_the_tensor_it_misses() {
    let mut no_post = toy_tensors(1);
    no_post.push(ones_write("blk.0.post_ffw_norm.weight", vec![8]));
    assert!(load_err(&toy_meta("gemma3", 1), &no_post).contains("missing tensor blk.0.post_attention_norm.weight"));
    // a phi3 file with unfused tensors: phi3 reads attn_qkv
    assert!(load_err(&toy_meta("phi3", 1), &toy_tensors(1)).contains("missing tensor blk.0.attn_qkv.weight"));
    // llama does not read the Q/K norms, so a file without them loads
    let no_qk: Vec<_> = toy_tensors(1)
        .into_iter()
        .filter(|t| !t.name.ends_with("attn_q_norm.weight") && !t.name.ends_with("attn_k_norm.weight"))
        .collect();
    let (_d, file) = open(&toy_meta("llama", 1), &no_qk);
    load_model(&file, Arc::new(CpuBackend)).unwrap();
}

#[test]
fn rope_frequency_factors_are_refused_not_ignored() {
    let mut t = toy_tensors(1);
    t.push(ones_write("rope_freqs.weight", vec![2]));
    let err = load_err(&toy_meta("llama", 1), &t);
    assert!(err.contains("rope_freqs.weight"), "{err}");
}

#[test]
fn regression_a_loaded_file_with_a_bias_tensor_is_refused() {
    // regression: a GGUF with biases loaded and ran without them. The whole load refuses it.
    let mut t = toy_tensors(1);
    t.push(ones_write("blk.0.attn_q.bias", vec![8]));
    let err = load_err(&toy_meta("llama", 1), &t);
    assert!(err.contains("blk.0.attn_q.bias"), "{err}");
}

#[test]
fn regression_the_model_head_applies_final_logit_softcapping() {
    // regression: `final_logit_softcapping` was ignored. A forward's logits are the
    // uncapped file's through c · tanh(x / c), for the prompt and for a decode step.
    let c = 0.1f32;
    let plain = toy_meta("llama", 1);
    let mut capped = plain.clone();
    capped.insert("llama.final_logit_softcapping".into(), MetaValue::F32(c));
    let logits = |meta: &BTreeMap<String, MetaValue>| {
        let (_d, file) = open(meta, &toy_tensors(1));
        let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
        let (prompt, step) = run(model.as_ref());
        [prompt, step].concat()
    };
    let (raw, got) = (logits(&plain), logits(&capped));
    assert!(raw.iter().any(|x| x.abs() > c), "the toy's logits reach past the cap: {raw:?}");
    assert_eq!(raw.len(), got.len());
    for (x, y) in raw.iter().zip(&got) {
        let want = c * (x / c).tanh();
        assert!((y - want).abs() < 1e-6, "{x} capped to {y}, want {want}");
    }
}

#[test]
fn the_activation_and_norm_variants_change_the_logits() {
    // gemma3 vs the same weights as llama: GeGLU, embedding scale, NEOX and the sandwich
    // norms are all live (a variant that silently did nothing would leave them equal).
    let mut t = toy_tensors(1);
    t.push(f32_write("blk.0.post_attention_norm.weight", vec![8], 0.5));
    t.push(f32_write("blk.0.post_ffw_norm.weight", vec![8], 0.5));
    let (_d, g) = open(&toy_meta("gemma3", 1), &t);
    let (_e, l) = open(&toy_meta("llama", 1), &t);
    let gemma = load_model(&g, Arc::new(CpuBackend)).unwrap();
    let llama = load_model(&l, Arc::new(CpuBackend)).unwrap();
    assert_ne!(run(gemma.as_ref()), run(llama.as_ref()));
}

#[test]
fn regression_a_matrix_read_only_by_row_is_not_reordered_for_matmuls() {
    // regression: an untied token embedding, and a fused tensor about to be split, were
    // uploaded in the CPU's matmul layout: rewritten for a kernel that never reads them.
    use bfi_core::{Backend, DType, Storage};
    use bfi_gguf::{synthetic_blocks, TYPE_Q8_0};
    let data = synthetic_blocks(TYPE_Q8_0, 48, 5).unwrap();
    let matrix = |name: &str| TensorWrite { name: name.into(), dims: vec![32, 48], ty: bfi_gguf::lookup_type(TYPE_Q8_0).unwrap(), data: data.clone() };
    let in_groups = |t: &bfi_core::Tensor| matches!(t.storage, Storage::Interleaved(_));
    let layout = in_groups(&CpuBackend.upload_quant(&[48, 32], DType::Q8_0, &data).unwrap());
    if !layout {
        bfi_core::skip_test("no weight is stored in groups here");
    }
    let embedding = |tensors: &[TensorWrite]| {
        let (_d, file) = open(&toy_meta("llama", 1), tensors);
        crate::weights::WeightSource::new(&file, None).load(&CpuBackend, "token_embd.weight").unwrap()
    };
    let tied = embedding(&[matrix("token_embd.weight")]);
    let untied = embedding(&[matrix("token_embd.weight"), matrix("output.weight")]);
    assert_eq!((in_groups(&tied), in_groups(&untied)), (layout, false));
    assert_eq!(tied.packed_bytes().unwrap(), untied.packed_bytes().unwrap());

    let (split, one) = (Fused::QkvAndGateUp, Fused::None);
    assert!(split.splits("blk.3.attn_qkv.weight") && split.splits("blk.3.ffn_up.weight"));
    assert!(!split.splits("blk.3.ffn_down.weight") && !one.splits("blk.3.ffn_up.weight"));
}

/// `BfiEngine`'s CPU load of a file: a session of 8 tokens.
fn stream(meta: &BTreeMap<String, MetaValue>, tensors: &[TensorWrite]) -> anyhow::Result<crate::Session> {
    stream_onto(Arc::new(CpuBackend), meta, tensors)
}

fn stream_onto(backend: Arc<dyn bfi_core::Backend>, meta: &BTreeMap<String, MetaValue>, tensors: &[TensorWrite]) -> anyhow::Result<crate::Session> {
    let (stream, tensors) = crate::test_fixtures::streamed_whole(&write_gguf(meta, tensors).unwrap());
    let mut loader = crate::StreamLoader::new(backend, stream.header().unwrap())?;
    for t in tensors {
        loader.accept(t)?;
    }
    loader.finish(8, bfi_core::DType::F32)
}

#[test]
fn regression_each_family_streams_to_the_file_loads_logits() {
    // regression: BfiEngine refused every family but qwen3.
    for (arch, tensors) in family_toys() {
        let mut meta = toy_meta(arch, 2);
        // gemma3: the first layer sees the last two tokens, the second the whole context.
        meta.insert(format!("{arch}.attention.sliding_window"), MetaValue::U32(2));
        meta.insert(format!("{arch}.attention.sliding_window_pattern"), MetaValue::U32(2));
        let (_d, file) = open(&meta, &tensors);
        let want = run(load_model(&file, Arc::new(CpuBackend)).unwrap().as_ref());
        let mut session = stream(&meta, &tensors).unwrap_or_else(|e| panic!("{arch}: {e:#}"));
        assert_eq!(session.architecture(), arch);
        let got = (session.forward(&[1, 2, 0]).unwrap(), session.forward(&[3]).unwrap());
        assert_eq!(got, want, "{arch}");
        // One token at a time gives the prompt's logits.
        session.rewind(0);
        let steps: Vec<Vec<f32>> = [1, 2, 0, 3].iter().map(|&id| session.forward(&[id]).unwrap()).collect();
        assert_eq!((&steps[2], &steps[3]), (&want.0, &want.1), "{arch}");
    }
}

#[test]
fn regression_a_streamed_load_uploads_the_tables_the_file_load_does() {
    // regression: the file load alone kept an untied embedding and a fused tensor as tables.
    // A streamed one had the CPU reorder both for matmuls that never read them.
    let packed = |t: &TensorWrite| {
        let (name, dims) = (t.name.clone(), t.dims.clone());
        if dims.len() < 2 {
            return TensorWrite { name, dims, ty: t.ty, data: t.data.clone() };
        }
        let values = t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let data = values.flat_map(|v| bfi_gguf::f32_to_f16(v).to_le_bytes()).collect();
        TensorWrite { name, dims, ty: bfi_gguf::lookup_type(bfi_gguf::TYPE_F16).unwrap(), data }
    };
    for (arch, tensors) in family_toys() {
        for untied in [false, true] {
            let mut toy: Vec<TensorWrite> = tensors.iter().map(packed).collect();
            if untied {
                toy.push(packed(&f32_write("output.weight", vec![8, 4], 0.01)));
            }
            let (meta, backend) = (toy_meta(arch, 2), Arc::new(Recording::new()));
            let (_d, file) = open(&meta, &toy);
            load_model(&file, backend.clone()).unwrap();
            let from_file = backend.take_uploads();
            stream_onto(backend.clone(), &meta, &toy).unwrap();
            assert_eq!(backend.take_uploads(), from_file, "{arch}, untied {untied}");

            let tables: Vec<&[usize]> = from_file.iter().filter(|(how, _)| *how == "upload_table").map(|(_, shape)| &shape[..]).collect();
            let mut want: Vec<&[usize]> = if untied { vec![&[4, 8][..]] } else { vec![] };
            if arch == "phi3" {
                want.extend([&[16, 8][..], &[16, 8], &[32, 8], &[32, 8]]);
            }
            assert_eq!(tables, want, "{arch}, untied {untied}");
        }
    }
}

#[test]
fn a_streamed_family_refuses_what_its_file_load_refuses() {
    for (arch, tensors) in family_toys() {
        let refused = |meta: &BTreeMap<String, MetaValue>, t: &[TensorWrite], what: &str| {
            let error = stream(meta, t).err().unwrap_or_else(|| panic!("{arch} ran with {what}")).to_string();
            assert!(error.contains(what), "{arch}: {error}");
            let file = load_err(meta, t);
            assert!(file.contains(&error), "{arch}: streamed: {error}; from a file: {file}");
        };
        let meta = toy_meta(arch, 2);
        let with = |name: &str| {
            let mut t = toy_tensors(0);
            t.push(ones_write(name, vec![2]));
            t
        };
        refused(&meta, &with("blk.0.attn_q.bias"), "blk.0.attn_q.bias");
        if arch == "llama" {
            refused(&meta, &with("rope_freqs.weight"), "rope_freqs.weight");
        }
        let mut experts = meta.clone();
        experts.insert(format!("{arch}.expert_count"), MetaValue::U32(8));
        refused(&experts, &tensors, "expert_count=8");
        refused(&meta, &toy_tensors(0), "missing tensor blk.0.");
    }
}
