// Branch-only: decode cost per token of a 28-layer toy qwen3 and a 2-layer qwen35.
use super::fixtures::*;
use crate::*;
use bfi_core::CpuBackend;
use bfi_gguf::{writer::write_gguf, MetaValue};
use std::sync::Arc;

#[path = "count.rs"]
mod count;
use count::cost;

#[test]
fn state_cost() {
    let mut meta = qwen3_toy_meta(28, 16);
    meta.insert("qwen3.context_length".into(), MetaValue::U32(4096));
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
    ];
    (0..28).for_each(|i| tensors.extend(qwen3_dense_layer_f32(i, 16)));
    let (_d, file) = open_bytes(&write_gguf(&meta, &tensors).unwrap());
    let qwen3 = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = SeqState::allocate(&qwen3.state_layout());
    for n in [8, 64, 512] {
        cost("decode qwen3 28 layers", n, 2000, || (), |()| {
            state.n = n;
            qwen3.forward(&[1], &[n as i32], &mut state).unwrap();
        });
    }
    let (_d, file) = open_bytes(&qwen35_toy(None, 4));
    let hybrid = load_model(&file, Arc::new(CpuBackend)).unwrap();
    let mut state = SeqState::allocate(&hybrid.state_layout());
    let room = hybrid.n_ctx() - 1;
    for n in [1, room / 2, room] {
        cost("decode qwen35 2 layers", n, 5000, || (), |()| {
            state.n = n;
            hybrid.forward(&[1], &[n as i32], &mut state).unwrap();
        });
    }
    // One rejected draft: save, then go back.
    for layers in [4, 16, 64] {
        let mut layout = hybrid.state_layout();
        (layout.n_layer, layout.n_recurrent, layout.recurrent_shape) = (layers, layers, [8, 64, 64]);
        let mut state = SeqState::allocate(&layout);
        cost("draft rollback, recurrent layers", layers, 300, || (), |()| {
            let saved = state.recurrent.clone(); // BEFORE
            state.recurrent = saved; // BEFORE
            let from = state.checkpoint(); // AFTER
            state.n = 2; // AFTER
            state.roll_back(from, 1).unwrap(); // AFTER
            state.n = 0;
        });
        layout.n_recurrent = 0;
        let mut state = SeqState::allocate(&layout);
        cost("draft rollback, KV-only layers", layers, 3000, || (), |()| {
            let kv_only = !state.recurrent.iter().any(Option::is_some); // BEFORE
            state.n = 2; // BEFORE
            assert!(kv_only && state.rewind(1)); // BEFORE
            let from = state.checkpoint(); // AFTER
            state.n = 2; // AFTER
            state.roll_back(from, 1).unwrap(); // AFTER
            state.n = 0;
        });
    }
}
