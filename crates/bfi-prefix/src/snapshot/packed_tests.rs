//! A packed KV cache (f16 / q8_0, `BFI_KV_TYPE`) keeps only the rows its sequence used,
//! like an f32 one, and restores to the cache a fresh sequence would allocate.

use bfi_core::{DType, Storage, Tensor};
use bfi_models::kv_cache::zeroed;

use super::{borrowed_entry_bytes, Kept};
use crate::PrefixCache;

const CTX: usize = 64;
/// One head of 32: one `block_q8_0` (34 bytes) per position.
const ROW: usize = 34;

fn packed(n: usize, dtype: DType) -> Tensor {
    let mut t = zeroed([CTX, 1, 32], dtype);
    let Storage::Quant { bytes, .. } = &mut t.storage else { panic!("{dtype:?} cache is packed") };
    let row = bytes.len() / CTX;
    for (i, b) in bytes.iter_mut().enumerate().take(n * row) {
        *b = (i % 251 + 1) as u8;
    }
    t
}

fn bytes(t: &Tensor) -> &[u8] {
    match &t.storage {
        Storage::Quant { bytes, .. } => bytes,
        Storage::F32(_) | Storage::Interleaved(_) => panic!("expected a packed tensor"),
    }
}

fn q8_state(n: usize) -> bfi_models::SeqState {
    bfi_models::SeqState { n, k: vec![packed(n, DType::Q8_0)], v: vec![packed(n, DType::Q8_0)], recurrent: vec![None] }
}

#[test]
fn regression_a_q8_0_cache_keeps_only_its_prefix_rows_and_round_trips() {
    let n = 5;
    let t = packed(n, DType::Q8_0);
    for kept in [Kept::from_borrowed(&t, n), Kept::from_owned(t.clone(), n)] {
        assert!(matches!(kept, Kept::Packed { .. }), "sliced, not kept whole");
        assert_eq!(kept.bytes(), n * ROW, "only the used rows, not all {CTX}");
        let back = kept.restore();
        assert_eq!(back.shape, t.shape);
        assert_eq!(back.dtype, DType::Q8_0);
        assert_eq!(bytes(&back)[..n * ROW], bytes(&t)[..n * ROW], "the used rows come back exactly");
        assert!(bytes(&back)[n * ROW..].iter().all(|&b| b == 0), "the rest is a fresh cache's");
        assert_eq!(bytes(&back).len(), bytes(&t).len());
    }
    assert_eq!(Kept::borrowed_bytes(&t, n), n * ROW);
}

#[test]
fn an_f16_cache_is_sliced_by_rows_too() {
    let t = packed(3, DType::F16);
    let kept = Kept::from_borrowed(&t, 3);
    assert_eq!(kept.bytes(), 3 * 32 * 2);
    assert_eq!(bytes(&kept.restore()), bytes(&t));
}

#[test]
fn regression_a_q8_0_entry_is_counted_by_its_used_rows() {
    let (n, state) = (6, q8_state(6));
    let logits = bfi_models::Logits { values: vec![0.1, 0.2] };
    let estimate = borrowed_entry_bytes(n, &state, n, 2);
    assert_eq!(estimate, n * 4 + 2 * 4 + 2 * n * ROW);
    let mut c = PrefixCache::new(1 << 20);
    let tokens: Vec<u32> = (0..n as u32).collect();
    c.insert_copy(&tokens, &state, &logits);
    assert_eq!(c.used_bytes(), estimate, "the counted bytes are the ones kept");

    let hit = c.lookup(&tokens).expect("cached");
    let (restored, back) = c.restore(hit).expect("restores");
    assert_eq!(back.map(|l| l.values), Some(logits.values));
    assert_eq!(restored.n, n);
    assert_eq!(bytes(&restored.k[0]), bytes(&state.k[0]));
    assert_eq!(bytes(&restored.v[0]), bytes(&state.v[0]));
}
