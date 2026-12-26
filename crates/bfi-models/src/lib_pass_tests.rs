//! A prompt longer than one pass of the stack (`decoder::PASS_TOKENS`): the same bits as one
//! pass over all of it, from an empty sequence and from a cached prefix.

use bfi_core::Tensor;
use bfi_gguf::GgufFile;

use super::family_tests::{family_toys, toy_meta};
use super::hybrid_fixtures::Hybrid;
use super::*;
use crate::decoder::PASS_TOKENS;
use crate::test_fixtures::typed_toy_of;
use crate::test_recording::Recording;
use crate::tutil;

const CTX: u32 = 2048;
/// Prompt lengths on both sides of one and of two passes.
const LENS: [usize; 4] = [PASS_TOKENS - 1, PASS_TOKENS, PASS_TOKENS + 1, 2 * PASS_TOKENS + 1];
/// Tokens already in the state: none, or a cached prefix that is no multiple of anything.
const PREFIXES: [usize; 2] = [0, 7];

fn load(bytes: &[u8], backend: Arc<dyn Backend>) -> Box<dyn Model> {
    load_model(&GgufFile::from_bytes("toy.gguf", bytes.to_vec()).unwrap(), backend).unwrap()
}

fn q4_k() -> &'static bfi_gguf::GgmlType {
    bfi_gguf::lookup_type(TYPE_Q4_K).unwrap()
}

/// `n` tokens every toy's vocabulary has.
fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 7 + i / 5) % 4).collect()
}

fn positions(at: usize, n: usize) -> Vec<i32> {
    (at as i32..(at + n) as i32).collect()
}

fn bits(l: &Logits) -> Vec<u32> {
    l.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// Every kind of decoder: qwen3 on the integer kernels, the three dense families (gemma3 with
/// a two-token window), and a gated-delta layer before a full one.
fn toys() -> Vec<(&'static str, Vec<u8>)> {
    let mut toys = vec![("qwen3", typed_toy_of(q4_k(), CTX))];
    for (arch, tensors) in family_toys() {
        let mut meta = toy_meta(arch, 2);
        for (key, v) in [("context_length", CTX), ("attention.sliding_window", 2), ("attention.sliding_window_pattern", 2)] {
            meta.insert(format!("{arch}.{key}"), MetaValue::U32(v));
        }
        toys.push((arch, write_gguf(&meta, &tensors).unwrap()));
    }
    let mut hybrid = Hybrid::quantized(TYPE_Q4_K);
    hybrid.meta.insert("qwen35.context_length".into(), MetaValue::U32(CTX));
    toys.push(("qwen35", write_gguf(&hybrid.meta, &hybrid.tensors).unwrap()));
    toys
}

#[test]
fn regression_a_prompt_cut_into_passes_has_the_bits_of_one_pass() {
    // regression: the whole prompt was one pass, so the buffers of a pass grew with its length.
    let all = tokens(PREFIXES[1] + LENS[3] + 1);
    for (arch, bytes) in toys() {
        let ops = Arc::new(Recording::new());
        let model = load(&bytes, ops.clone());
        let passes = || ops.take().iter().filter(|op| **op == "get_rows").count();
        let mut state = SeqState::allocate(&model.state_layout());
        passes();
        let whole = model.forward_each(&all, &positions(0, all.len()), &mut state).unwrap();
        assert_eq!(passes(), 1, "{arch}: the reference is one pass");
        for prefix in PREFIXES {
            for len in LENS {
                let what = format!("{arch}: {len} tokens after {prefix}");
                let (end, mut state) = (prefix + len, SeqState::allocate(&model.state_layout()));
                if prefix > 0 {
                    model.forward(&all[..prefix], &positions(0, prefix), &mut state).unwrap();
                }
                passes();
                let got = model.forward(&all[prefix..end], &positions(prefix, len), &mut state).unwrap();
                assert_eq!((passes(), state.n), (len.div_ceil(PASS_TOKENS), end), "{what}");
                assert_eq!(bits(&got), bits(&whole[end - 1]), "{what}");
                // The state it leaves gives the next token its bits too.
                let next = model.forward(&all[end..end + 1], &positions(end, 1), &mut state).unwrap();
                assert_eq!(bits(&next), bits(&whole[end]), "{what}, then one");
            }
        }
    }
}

#[test]
fn an_embedding_of_a_long_input_has_the_bits_of_one_pass() {
    let model = load(&typed_toy_of(q4_k(), CTX), Arc::new(CpuBackend));
    let ids = tokens(LENS[3]);
    let mut state = SeqState::allocate(&model.state_layout());
    let got = embed_ids(model.as_ref(), &ids, &mut state).unwrap();

    let mut state = SeqState::allocate(&model.state_layout());
    let hidden = model.decoder().unwrap().hidden(&ids, &positions(0, ids.len()), &mut state).unwrap();
    let file = GgufFile::from_bytes("toy.gguf", typed_toy_of(q4_k(), CTX)).unwrap();
    let norm: Tensor = tutil::f32_tensor(vec![256], file.dequant_f32("output_norm.weight").unwrap());
    let want = CpuBackend.rms_norm(&tutil::last_row(&hidden).unwrap(), &norm, 1e-6).unwrap();
    let mut want = tutil::as_f32(&want).unwrap().to_vec();
    crate::embed::l2_normalise(&mut want);
    assert_eq!(got, want);
}

#[test]
fn a_long_prompt_that_fails_leaves_the_state_at_its_start() {
    let model = load(&typed_toy_of(q4_k(), CTX), Arc::new(CpuBackend));
    let mut state = SeqState::allocate(&model.state_layout());
    model.forward(&tokens(3), &positions(0, 3), &mut state).unwrap();

    // Past the context: refused before the first pass.
    let n = CTX as usize - 2;
    let err = model.forward(&tokens(n), &positions(3, n), &mut state).unwrap_err().to_string();
    assert!(err.contains("KV overflow n=3 + t=2046 > n_ctx=2048"), "{err}");
    assert_eq!(state.n, 3);

    // In the second pass: a token the vocabulary does not have.
    let mut ids = tokens(PASS_TOKENS + 5);
    *ids.last_mut().unwrap() = 9999;
    assert!(model.forward(&ids, &positions(3, ids.len()), &mut state).is_err());
    assert_eq!(state.n, 3, "the first pass is taken back");
}
