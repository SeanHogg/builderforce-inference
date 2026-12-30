//! What a long prompt takes in memory on its way through a compressed attention: no more than
//! the plan says. A process of its own, for the allocator that counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, GgufFile, MetaValue, TYPE_F32};
use bfi_models::{attention_memory, load_model};

/// The system's allocator, and the bytes it has given out: now, and the most so far.
struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every answer is the system allocator's own; `alloc_zeroed` and `realloc` are the
// trait's, over these two.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(held, Relaxed);
        // SAFETY: the caller's layout, passed on.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Many heads, so that a few tokens take much memory and little time.
const N_HEAD: usize = 1024;
const N_EMBD: usize = 16;
const KV_RANK: usize = 168;
const N_ROT: usize = 2;
const N_PLAIN: usize = 2;
const N_VALUE: usize = 1;
const N_FF: usize = 8;
const N_VOCAB: usize = 4;
const N_TOKENS: usize = 128;

fn tensor(name: &str, dims: &[usize]) -> TensorWrite {
    let n: usize = dims.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i * 7919 % 2003) as f32 / 2003.0 + 0.01).collect();
    let dims = dims.iter().map(|&d| d as u64).collect();
    TensorWrite { name: name.into(), dims, ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&values) }
}

/// One dense layer of a lite `deepseek2`, whose queries come from one matrix.
fn model() -> GgufFile {
    let keys = [
        ("block_count", 1),
        ("embedding_length", N_EMBD),
        ("feed_forward_length", N_FF),
        ("context_length", N_TOKENS),
        ("attention.head_count", N_HEAD),
        ("attention.head_count_kv", 1),
        ("attention.key_length", KV_RANK + N_ROT),
        ("attention.value_length", KV_RANK),
        ("attention.key_length_mla", N_PLAIN + N_ROT),
        ("attention.value_length_mla", N_VALUE),
        ("attention.kv_lora_rank", KV_RANK),
        ("rope.dimension_count", N_ROT),
        ("leading_dense_block_count", 1),
    ];
    let mut meta: BTreeMap<String, MetaValue> =
        keys.into_iter().map(|(key, n)| (format!("deepseek2.{key}"), MetaValue::U32(n as u32))).collect();
    meta.insert("general.architecture".into(), MetaValue::String("deepseek2".into()));
    let tensors = [
        tensor("token_embd.weight", &[N_EMBD, N_VOCAB]),
        tensor("output_norm.weight", &[N_EMBD]),
        tensor("blk.0.attn_norm.weight", &[N_EMBD]),
        tensor("blk.0.attn_q.weight", &[N_EMBD, N_HEAD * (N_PLAIN + N_ROT)]),
        tensor("blk.0.attn_kv_a_mqa.weight", &[N_EMBD, KV_RANK + N_ROT]),
        tensor("blk.0.attn_kv_a_norm.weight", &[KV_RANK]),
        tensor("blk.0.attn_k_b.weight", &[N_PLAIN, KV_RANK, N_HEAD]),
        tensor("blk.0.attn_v_b.weight", &[KV_RANK, N_VALUE, N_HEAD]),
        tensor("blk.0.attn_output.weight", &[N_HEAD * N_VALUE, N_EMBD]),
        tensor("blk.0.ffn_norm.weight", &[N_EMBD]),
        tensor("blk.0.ffn_gate.weight", &[N_EMBD, N_FF]),
        tensor("blk.0.ffn_up.weight", &[N_EMBD, N_FF]),
        tensor("blk.0.ffn_down.weight", &[N_FF, N_EMBD]),
    ];
    GgufFile::from_bytes("m.gguf", write_gguf(&meta, &tensors).unwrap()).unwrap()
}

#[test]
fn regression_a_long_prompt_takes_the_memory_that_is_planned() {
    // regression: every token's queries and weighted rows were held at once, 5.3 GiB for a
    // prompt of 32,768 tokens of GLM 4.7 Flash.
    let file = model();
    let planned = attention_memory(file.header()).unwrap().bytes(N_TOKENS as u64) as usize;
    let queries = N_TOKENS * N_HEAD * (KV_RANK + N_ROT) * 4;
    assert!(queries > planned, "the whole prompt's queries alone, {queries} bytes, do not fit in {planned}");

    let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = model.new_state(N_TOKENS).unwrap();
    let tokens: Vec<u32> = (0..N_TOKENS as u32).map(|i| i % N_VOCAB as u32).collect();
    let pos: Vec<i32> = (0..N_TOKENS as i32).collect();
    // What the threads keep for the next step is made by the first.
    model.forward(&tokens[..1], &pos[..1], &mut state).unwrap();
    let before = HELD.load(Relaxed);
    PEAK.store(before, Relaxed);
    let logits = model.forward(&tokens[1..], &pos[1..], &mut state).unwrap();
    let took = PEAK.load(Relaxed) - before;
    assert!(logits.values.iter().all(|v| v.is_finite()));
    // The other rows of a step, and the kernels' own buffers, are small beside it.
    assert!(took <= planned + (8 << 20), "{took} bytes, {planned} planned");
}
