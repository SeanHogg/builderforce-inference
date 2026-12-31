use super::{gpu, pattern, read};
use bfi_gguf::{synthetic_blocks, QK_K, TYPE_Q4_K, TYPE_Q6_K};

/// Check every partial tile length and every slot against the independent
/// single-token path. Odd row widths in blocks alternate Q6_K word alignment.
#[test]
fn regression_prefill_reuses_each_k_weight_without_changing_any_token_bits() {
    let Some(g) = gpu() else { return };
    let (rows, blocks) = (5, 3);
    let width = blocks * QK_K;
    let xs = pattern(70 * width, 41);
    for id in [TYPE_Q4_K, TYPE_Q6_K] {
        let bytes = synthetic_blocks(id, rows * blocks, 89).unwrap();
        let w = g.upload_weight("w", id, &[width as u64, rows as u64], &bytes).unwrap();
        let mut expected = Vec::new();
        for x in xs.chunks_exact(width) {
            let values = read(&g, &g.matmul(&w, &g.upload_f32(x), 1));
            assert!(values.iter().all(|v| v.is_finite()));
            expected.extend(values.into_iter().map(f32::to_bits));
        }
        for tokens in (2..=17).chain([31, 32, 33, 64, 70]) {
            let x = g.upload_f32(&xs[..tokens * width]);
            let values = read(&g, &g.matmul(&w, &x, tokens));
            let bits: Vec<_> = values.into_iter().map(f32::to_bits).collect();
            assert_eq!(bits, &expected[..tokens * rows], "type {id}, {tokens} tokens");
        }
    }
}
