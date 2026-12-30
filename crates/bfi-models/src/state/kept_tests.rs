//! A packed KV cache (f16 / q8_0, `BFI_KV_TYPE`) keeps only the rows its sequence used, and
//! restores to the cache a fresh sequence would allocate.

use super::*;
use crate::kv_cache::zeroed;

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

#[test]
fn regression_a_q8_0_cache_keeps_only_its_prefix_rows_and_round_trips() {
    let n = 5;
    let t = packed(n, DType::Q8_0);
    for kept in [Kept::from_borrowed(&t, n).unwrap(), Kept::from_owned(t.clone(), n)] {
        assert!(matches!(kept, Kept::Packed { .. }), "sliced, not kept whole");
        assert_eq!(kept.bytes(), n * ROW, "only the used rows, not all {CTX}");
        let back = kept.restore(n).unwrap();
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
    let kept = Kept::from_borrowed(&t, 3).unwrap();
    assert_eq!(kept.bytes(), 3 * 32 * 2);
    assert_eq!(bytes(&kept.restore(3).unwrap()), bytes(&t));
}

#[test]
fn regression_rows_come_back_with_room_for_their_tokens_and_not_for_all_there_was() {
    // regression: a few tokens of a long conversation got the memory of all of it.
    const LONG: usize = 2000;
    for dtype in [DType::F32, DType::F16, DType::Q8_0] {
        let mut t = zeroed([LONG, 1, 32], dtype);
        match &mut t.storage {
            Storage::F32(values) => values.iter_mut().enumerate().for_each(|(i, x)| *x = i as f32),
            Storage::Quant { bytes, .. } => bytes.iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8),
            Storage::Interleaved(_) => panic!("a cache is never interleaved"),
        }
        let back = Kept::from_borrowed(&t, 1000).unwrap().restore(10).unwrap();
        let rows = kv_rows(10, LONG);
        assert_eq!((back.shape.as_slice(), back.dtype), (&[rows, 1, 32][..], dtype));
        assert!(rows < 1000);
        let (first, last) = (Kept::from_borrowed(&back, 10).unwrap(), Kept::from_borrowed(&t, 10).unwrap());
        assert_eq!(first.bytes(), last.bytes());
        match (first, last) {
            (Kept::Rows { used: a, .. }, Kept::Rows { used: b, .. }) => assert_eq!(a, b),
            (Kept::Packed { used: a, .. }, Kept::Packed { used: b, .. }) => assert_eq!(a, b),
            _ => panic!("{dtype:?}: two kinds of rows"),
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn regression_a_capacity_that_cannot_be_allocated_is_an_error() {
    // regression: laying the rows back ended the process.
    const HUGE: usize = 1 << 50;
    let rows = Kept::Rows { shape: vec![HUGE, 1, 32], used: vec![1.0; 32] };
    assert!(rows.restore(HUGE).is_err());
    assert!(Kept::join(&[&rows, &rows], HUGE).is_err());
    assert_eq!(Kept::join(&[&rows, &rows], 2).unwrap().shape, [2, 1, 32], "the rows alone fit");
    assert!(Kept::join(&[&rows, &rows], 1).is_err(), "two rows in a tensor of one");
    for dtype in [DType::F16, DType::Q8_0] {
        let packed = Kept::Packed { shape: [HUGE, 1, 32], dtype, used: vec![1; ROW] };
        assert!(packed.restore(HUGE).is_err(), "{dtype:?}");
        assert!(Kept::join(&[&packed], 1).is_err(), "packed rows are not paged");
    }
}

#[test]
fn a_weight_stored_in_groups_is_not_copied_into_a_state() {
    let (rows, n_in) = (16, 256);
    let bytes = bfi_gguf::synthetic_blocks(bfi_gguf::TYPE_Q4_K, rows, 3).unwrap();
    let weight = CpuBackend.upload_quant(&[rows, n_in], DType::Q4_K, &bytes).unwrap();
    // GGUF rows, on a CPU without the layout, are any other packed tensor: kept whole.
    let in_groups = matches!(weight.storage, Storage::Interleaved(_));
    if !in_groups {
        bfi_core::skip_test("no weight is stored in groups here");
    }
    assert_eq!(Kept::from_borrowed(&weight, 1).is_err(), in_groups);
}
