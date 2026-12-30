//! qwen35 at row widths every block type fits: quantized weights however a prompt is cut,
//! Hadamard-folded weights against their plain twin, and the headers a load refuses.

use super::hybrid_fixtures::{f32_matrix, plain_values, Hybrid, DELTA, WIDTH};
use super::qwen35_tests::logits_in_calls;
use super::*;
use crate::lora::{write_f32_tensors, LoraAdapter, LoraConfig};
use crate::test_fixtures::pattern;

const TOKENS: [u32; 7] = [1, 12, 3, 0, 7, 15, 3];
const BLOCK: usize = 64;

/// Every position's logits in one prefill.
fn prefill(m: &dyn Model) -> Vec<f32> {
    let mut state = SeqState::allocate(&m.state_layout());
    let rows = m.forward_each(&TOKENS, &[0, 1, 2, 3, 4, 5, 6], &mut state).unwrap();
    rows.into_iter().flat_map(|l| l.values).collect()
}

/// `m`'s bits for one prefill and for the same tokens cut into calls.
fn assert_every_cut_keeps_the_bits(m: &dyn Model, what: &str) {
    let whole = logits_in_calls(m, &TOKENS, &[7], |_| ());
    for lens in [&[1; 7][..], &[6, 1], &[1, 6], &[3, 4], &[2, 1, 1, 3], &[5, 1, 1]] {
        assert_eq!(logits_in_calls(m, &TOKENS, lens, |_| ()), whole, "{what}: calls of {lens:?}");
    }
}

#[test]
fn regression_quantized_weights_and_tiled_v_heads_keep_the_prefills_bits() {
    // The split test beside the F32 toy runs one V head and no integer kernel. These are
    // the types the published qwen35 files use, over 8 V heads on 2 Q/K heads.
    for ty in [TYPE_Q8_0, TYPE_Q4_K, bfi_gguf::TYPE_PQ2_0, bfi_gguf::TYPE_PTQ1_0] {
        let model = Hybrid::quantized(ty).load(None).unwrap();
        assert!(prefill(model.as_ref()).iter().all(|v| v.is_finite()), "type {ty}");
        assert_every_cut_keeps_the_bits(model.as_ref(), &format!("type {ty}"));
    }
}

fn signs() -> Vec<i32> {
    pattern(WIDTH, 77).iter().map(|v| if *v < 0.0 { -1 } else { 1 }).collect()
}

/// `rows` as a folded file stores them, by the definition: the V heads regrouped by K head
/// (`ssm_out`), the signs, then the Sylvester matrix of each block.
fn stored(name: &str, rows: &[f32]) -> Vec<f32> {
    let ((k_heads, v_heads, d), signs) = (DELTA, signs());
    let source = |i: usize| {
        if name != "blk.0.ssm_out.weight" {
            return i;
        }
        // Grouped head `g` is repeat `g % n` of K head `g / n`, for `n` V heads a K head.
        let (g, n) = (i / d, v_heads / k_heads);
        ((g % n) * k_heads + g / n) * d + i % d
    };
    let scale = (BLOCK as f32).sqrt();
    let entry = |i: usize, j: usize| if (i & j).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks(WIDTH) {
        let signed: Vec<f32> = (0..WIDTH).map(|i| row[source(i)] * signs[i] as f32).collect();
        for block in signed.chunks(BLOCK) {
            out.extend((0..BLOCK).map(|i| block.iter().enumerate().map(|(j, v)| entry(i, j) * v).sum::<f32>() / scale));
        }
    }
    out
}

/// [`Hybrid::plain`] as Bonsai 2 stores it: everything folded but beta and alpha.
fn folded(tied: bool) -> Hybrid {
    let plain = |name: &str| name.contains("ssm_beta") || name.contains("ssm_alpha");
    let mut toy = Hybrid::new(tied, |name, n_out, seed| {
        let values = plain_values(n_out, seed);
        f32_matrix(name, &if plain(name) { values } else { stored(name, &values) })
    });
    let foldable = |t: &&bfi_gguf::writer::TensorWrite| {
        let vector = t.name.contains("norm") || t.name.contains("conv") || t.name.ends_with("ssm_a") || t.name.ends_with("bias");
        !vector && !plain(&t.name) && t.name != "token_embd.weight"
    };
    let names = toy.tensors.iter().filter(foldable).map(|t| meta_str(&t.name)).collect();
    let ints = |v: Vec<i32>| MetaValue::Array(v.into_iter().map(MetaValue::I32).collect());
    let mut keys = vec![
        ("version", MetaValue::U32(1 + u32::from(tied))),
        ("block_size", MetaValue::U32(BLOCK as u32)),
        ("transform", meta_str("normalized-sylvester-walsh-hadamard")),
        ("axis", meta_str("input-last-dimension")),
        ("sign_mode", meta_str("explicit")),
        ("sign_widths", ints(vec![WIDTH as i32])),
        ("sign_values", ints(signs())),
        ("weight_names", MetaValue::Array(names)),
        ("inverse_weight_names", MetaValue::Array(vec![meta_str("token_embd.weight")])),
        ("gdn_v_grouped", MetaValue::Bool(true)),
    ];
    if tied {
        keys.push(("tied_output", MetaValue::Bool(true)));
    }
    toy.meta.extend(keys.into_iter().map(|(k, v)| (format!("prism.hadamard.{k}"), v)));
    toy
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 2e-3 * (1.0 + b.abs()))
}

#[test]
fn regression_a_folded_qwen35_answers_like_its_plain_weights() {
    // regression: Bonsai 2 files (`prism.hadamard.*`) loaded with every key ignored.
    for tied in [false, true] {
        let want = prefill(Hybrid::plain(tied).load(None).unwrap().as_ref());
        let toy = folded(tied);
        let model = toy.load(None).unwrap();
        let got = prefill(model.as_ref());
        assert!(close(&got, &want), "tied {tied}: {got:?} != {want:?}");
        assert_every_cut_keeps_the_bits(model.as_ref(), "folded");
        // The same bytes without the keys are another model.
        let ignored = Hybrid { meta: toy.meta.into_iter().filter(|(k, _)| !k.starts_with("prism.")).collect(), tensors: toy.tensors };
        assert!(!close(&prefill(ignored.load(None).unwrap().as_ref()), &want), "tied {tied}: the folding matters");
    }
}

#[test]
fn an_adapter_merges_into_folded_weights_as_into_plain_ones() {
    let key = |module: &str, half: &str| format!("model.layers.1.{module}.lora_{half}.weight");
    let keys = [("self_attn.q_proj", 2 * WIDTH), ("mlp.down_proj", WIDTH)].map(|(m, out)| (key(m, "A"), key(m, "B"), out));
    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = keys
        .iter()
        .flat_map(|(a, b, out)| [(a.as_str(), vec![2, WIDTH], pattern(2 * WIDTH, 5)), (b.as_str(), vec![*out, 2], pattern(2 * out, 6))])
        .collect();
    let config = LoraConfig { r: 2, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    let adapter = LoraAdapter::from_parts(config, &write_f32_tensors(&tensors)).unwrap();
    let run = |toy: Hybrid, adapter| prefill(toy.load(adapter).unwrap().as_ref());
    let want = run(Hybrid::plain(false), Some(&adapter));
    let got = run(folded(false), Some(&adapter));
    assert!(close(&got, &want), "{got:?} != {want:?}");
    assert!(!close(&want, &run(Hybrid::plain(false), None)), "the adapter matters");
}

#[test]
fn projections_of_one_input_are_folded_together() {
    let mut toy = folded(false);
    let Some(MetaValue::Array(names)) = toy.meta.get_mut("prism.hadamard.weight_names") else {
        panic!("weight_names");
    };
    names.retain(|n| n.as_str() != Some("blk.0.attn_gate.weight"));
    let err = format!("{:#}", toy.load(None).err().expect("refused"));
    assert!(err.contains("only some are Hadamard-folded"), "{err}");
}

#[test]
fn regression_headers_the_forward_pass_cannot_run_are_refused() {
    // regression: each of these loaded (or panicked, or reserved memory for the header's
    // word alone) and ran something else than the file describes.
    fn key(toy: &mut Hybrid, key: &str, value: MetaValue) {
        toy.meta.insert(format!("qwen35.{key}"), value);
    }
    let sections = |v: [u64; 4]| MetaValue::Array(v.map(MetaValue::U64).to_vec());
    type Edit = Box<dyn Fn(&mut Hybrid)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("block_count", Box::new(|t: &mut Hybrid| key(t, "block_count", MetaValue::U32(0)))),
        ("block_count", Box::new(|t: &mut Hybrid| key(t, "block_count", MetaValue::U32(u32::MAX)))),
        ("every block is an MTP block", Box::new(|t: &mut Hybrid| key(t, "nextn_predict_layers", MetaValue::U32(2)))),
        ("rope.dimension_count", Box::new(|t: &mut Hybrid| key(t, "rope.dimension_count", MetaValue::U32(WIDTH as u32)))),
        ("4th position", Box::new(move |t: &mut Hybrid| key(t, "rope.dimension_sections", sections([8, 8, 8, 40])))),
        ("overflow", Box::new(move |t: &mut Hybrid| key(t, "rope.dimension_sections", sections([u64::MAX, 1, 0, 0])))),
        // Delta layers only: no attention tensor whose shape would contradict the heads.
        ("are wider than", Box::new(|t: &mut Hybrid| {
            key(t, "full_attention_interval", MetaValue::U32(4));
            for field in ["attention.head_count", "attention.head_count_kv", "attention.key_length"] {
                key(t, field, MetaValue::U32(1 << 31));
            }
        })),
        ("context_length", Box::new(|t: &mut Hybrid| key(t, "context_length", MetaValue::U32(u32::MAX)))),
        ("values a layer", Box::new(|t: &mut Hybrid| key(t, "ssm.conv_kernel", MetaValue::U32(u32::MAX)))),
        ("ssm_conv1d", Box::new(|t: &mut Hybrid| t.tensor("blk.0.ssm_conv1d.weight").dims.insert(1, 1))),
        ("output.weight", Box::new(|t: &mut Hybrid| t.tensor("output.weight").dims = vec![WIDTH as u64 / 2, 32])),
        ("output_norm.weight", Box::new(|t: &mut Hybrid| {
            let norm = t.tensor("output_norm.weight");
            (norm.dims, norm.data) = (vec![1], vec![0; 4]);
        })),
        ("blk.1.attn_q.bias", Box::new(|t: &mut Hybrid| t.tensors.push(ones_write("blk.1.attn_q.bias", vec![2 * WIDTH as u64])))),
        ("blk.0.attn_qkv.bias", Box::new(|t: &mut Hybrid| t.tensors.push(ones_write("blk.0.attn_qkv.bias", vec![384])))),
    ];
    Hybrid::plain(false).load(None).unwrap();
    for (want, edit) in cases {
        let mut toy = Hybrid::plain(false);
        edit(&mut toy);
        let err = format!("{:#}", toy.load(None).err().unwrap_or_else(|| panic!("{want}: loaded")));
        assert!(err.contains(want), "{want}: {err}");
    }
}

/// Every position's logits, one token at a time.
fn decode(session: &mut Session) -> Vec<f32> {
    TOKENS.iter().flat_map(|&t| session.forward(&[t]).unwrap()).collect()
}

#[test]
fn regression_a_qwen35_streams_to_the_file_loads_bits() {
    // regression: BfiEngine refused qwen35.
    let toys = [
        ("Q8_0", Hybrid::quantized(TYPE_Q8_0)),
        ("PTQ1_0", Hybrid::quantized(bfi_gguf::TYPE_PTQ1_0)),
        ("tied", Hybrid::plain(true)),
        ("folded", folded(false)),
        ("folded and tied", folded(true)),
    ];
    for (what, mut toy) in toys {
        let want = prefill(toy.load(None).unwrap().as_ref());
        let mut session = toy.stream(None).unwrap();
        assert_eq!((session.architecture(), session.n_ctx()), ("qwen35", 8), "{what}");
        assert_eq!(decode(&mut session), want, "{what}");
        // A delta layer cannot drop tokens, so the next conversation starts over.
        session.rewind(1);
        assert_eq!(session.n_past(), 0, "{what}");
        let last = session.forward(&TOKENS).unwrap();
        assert_eq!(last, want[want.len() - last.len()..], "{what}: started over");

        toy.tensors.retain(|t| t.name != "blk.0.ssm_a");
        for error in [toy.stream(None).err(), toy.load(None).err()] {
            let error = format!("{:#}", error.expect("refused"));
            assert!(error.contains("missing tensor blk.0.ssm_a"), "{what}: {error}");
        }
    }
}

#[test]
fn regression_a_streamed_adapter_is_folded_like_the_weights_it_changes() {
    // regression: a streamed target was merged as if the file stored plain weights.
    let key = |half: &str| format!("model.layers.1.self_attn.o_proj.lora_{half}.weight");
    let (a, b) = (key("A"), key("B"));
    let halves = [(a.as_str(), vec![2, WIDTH], pattern(2 * WIDTH, 5)), (b.as_str(), vec![WIDTH, 2], pattern(2 * WIDTH, 6))];
    let config = LoraConfig { r: 2, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    let adapter = LoraAdapter::from_parts(config, &write_f32_tensors(&halves)).unwrap();
    for toy in [Hybrid::plain(false), folded(false)] {
        let want = prefill(toy.load(Some(&adapter)).unwrap().as_ref());
        assert_eq!(decode(&mut toy.stream(Some(&adapter)).unwrap()), want);
        assert_ne!(decode(&mut toy.stream(None).unwrap()), want, "the adapter matters");
    }
}

#[test]
fn regression_a_bad_header_is_its_own_error_with_an_adapter_too() {
    // regression: the file load said that the base has no tensor for the adapter's K, which
    // this file has in `attn_qkv`.
    let mut toy = Hybrid::plain(false);
    toy.tensor("blk.1.attn_k.weight").name = "blk.1.attn_qkv.weight".into();
    toy.meta.insert("qwen35.ssm.inner_size".into(), MetaValue::U32(1));
    let rows = WIDTH / 2;
    let halves = [
        ("model.layers.1.self_attn.k_proj.lora_A.weight", vec![1, WIDTH], pattern(WIDTH, 5)),
        ("model.layers.1.self_attn.k_proj.lora_B.weight", vec![rows, 1], pattern(rows, 6)),
    ];
    let config = LoraConfig { r: 1, alpha: 1.0, rslora: false, target_modules: None, base_model: None };
    let adapter = LoraAdapter::from_parts(config, &write_f32_tensors(&halves)).unwrap();
    for error in [toy.load(Some(&adapter)).err(), toy.stream(Some(&adapter)).err()] {
        let error = format!("{:#}", error.expect("refused"));
        assert!(error.contains("ssm.inner_size"), "{error}");
    }
}

#[test]
fn regression_a_loaders_sequence_shape_is_what_its_sequence_keeps() {
    // regression: the plan counted a K/V cache for the delta layer and nothing for its memory.
    let toy = Hybrid::quantized(TYPE_Q8_0);
    let bytes = write_gguf(&toy.meta, &toy.tensors).unwrap();
    let (stream, _) = crate::test_fixtures::streamed_whole(&bytes);
    let shape = StreamLoader::new(Arc::new(CpuBackend), stream.header().unwrap()).unwrap().sequence_shape();
    assert_eq!(shape.kv, KvShape { n_layer: 1, n_head_kv: 1, head_dim: WIDTH / 2, values: KvValues::Separate, trained_ctx: 16 });
    let mut session = toy.stream(None).unwrap();
    decode(&mut session);
    let kv = TOKENS.len() as u64 * kv_plan::kv_bytes_per_token(&shape.kv, false);
    assert_eq!(session.state().snapshot_bytes(TOKENS.len()) as u64, kv + shape.recurrent_bytes);
}
