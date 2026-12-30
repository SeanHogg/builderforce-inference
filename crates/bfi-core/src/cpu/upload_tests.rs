//! A weight put into the memory of another one is the weight a new buffer would hold. That it
//! asks for no memory then is shown in `tests/weight_out_of_memory.rs`.

use super::*;
use crate::cpu::CpuBackend;
use crate::Backend;
use bfi_gguf::{lookup_type, synthetic_blocks};

const N_IN: usize = 512;
/// Three types that some CPU keeps in groups, and one that none does.
const TYPES: [DType; 4] = [DType::Q4_K, DType::Q6_K, DType::Q8_0, DType::Q1_0];

fn gguf(dtype: DType, n_out: usize, seed: u32) -> Vec<u8> {
    let ty = lookup_type(dtype.ggml_id()).unwrap();
    synthetic_blocks(ty.id, n_out * N_IN / ty.block_elems, seed).unwrap()
}

/// `bytes` kept in their rows, in the memory of `spare` where that fits.
fn upload(spare: Option<Tensor>, dtype: DType, n_out: usize, bytes: &[u8]) -> Tensor {
    let mut rows = Tensor::reuse_packed(spare, bytes.len()).unwrap();
    rows.copy_from_slice(bytes);
    CpuBackend.upload_table_vec(&[n_out, N_IN], dtype, rows).unwrap()
}

#[test]
fn a_weight_in_the_memory_of_any_spare_one_holds_its_own_bytes() {
    for dtype in TYPES {
        for n_out in [15, 48, 49] {
            let (old, new) = (gguf(dtype, n_out, 1), gguf(dtype, n_out, 2));
            assert_ne!(old, new);
            let spares = [
                None,
                Some(upload(None, dtype, n_out, &old)),
                Some(upload(None, dtype, n_out + 16, &gguf(dtype, n_out + 16, 3))),
                Some(upload(None, DType::Q5_K, 2, &gguf(DType::Q5_K, 2, 3))),
                Some(Tensor::f32(vec![2], vec![1.0, 2.0])),
                // In groups, where this CPU has some for the type.
                Some(CpuBackend.upload_quant(&[n_out, N_IN], dtype, &old).unwrap()),
            ];
            for (i, spare) in spares.into_iter().enumerate() {
                let w = upload(spare, dtype, n_out, &new);
                assert_eq!((w.shape.as_slice(), w.dtype), (&[n_out, N_IN][..], dtype));
                assert_eq!(w.packed_bytes().unwrap(), &new[..], "{dtype:?}, {n_out} rows, spare {i}");
            }
        }
    }
}

#[test]
fn rows_take_the_very_memory_of_a_spare_weight_of_their_size() {
    for dtype in TYPES {
        let memory = |w: &Tensor| match &w.storage {
            Storage::Quant { bytes, .. } => bytes.as_ptr(),
            _ => panic!("{dtype:?} is not in its rows"),
        };
        let spare = upload(None, dtype, 48, &gguf(dtype, 48, 1));
        let old = memory(&spare);
        assert_eq!(memory(&upload(Some(spare), dtype, 48, &gguf(dtype, 48, 2))), old, "{dtype:?}");
    }
}

#[test]
fn a_spare_weight_that_a_clone_still_reads_keeps_its_bytes() {
    for dtype in TYPES {
        let (old, new) = (gguf(dtype, 32, 1), gguf(dtype, 32, 2));
        for spare in [upload(None, dtype, 32, &old), CpuBackend.upload_quant(&[32, N_IN], dtype, &old).unwrap()] {
            let read = spare.clone();
            let w = upload(Some(spare), dtype, 32, &new);
            assert_eq!(read.packed_bytes().unwrap(), &old[..], "{dtype:?}");
            assert_eq!(w.packed_bytes().unwrap(), &new[..], "{dtype:?}");
        }
    }
}

#[test]
fn a_locked_spare_is_unlocked_before_its_memory_is_used_again() {
    let (dtype, n_out) = (DType::Q1_0, 1024);
    let bytes = gguf(dtype, n_out, 1);
    let Ok(guard) = bfi_gguf::lock_resident(&bytes) else {
        return; // a refused lock (RLIMIT_MEMLOCK) leaves nothing to release
    };
    let (memory, locked) = (bytes.as_ptr(), guard.locked_len() as u64);
    assert!(locked > 0);
    let storage = Storage::Quant { ggml_id: dtype.ggml_id(), pin: Pin::new(Some(guard)), bytes };
    let before = bfi_gguf::mlock_report().released_bytes;
    let memory_after = Tensor { shape: vec![n_out, N_IN], dtype, storage }.into_packed_memory();
    assert_eq!(memory_after.as_ptr(), memory);
    assert!(bfi_gguf::mlock_report().released_bytes >= before + locked);
}
