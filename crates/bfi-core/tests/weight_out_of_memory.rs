//! A machine without memory for a weight: its upload, and reading its GGUF rows back, end in
//! an error. A process of its own, for the allocator and for `BFI_WEIGHT_LAYOUT`, which is
//! read once.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use bfi_core::{Backend, CpuBackend, DType, Storage, Tensor};
use bfi_gguf::synthetic_blocks;

/// The system's allocator without room for `LIMIT` bytes at once.
struct Limited;
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

// SAFETY: a null pointer is a refusal; everything else is the system allocator's own answer.
// `alloc_zeroed` and `realloc` are the trait's, over these two.
unsafe impl GlobalAlloc for Limited {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on.
        if layout.size() < LIMIT.load(Relaxed) { unsafe { System.alloc(layout) } } else { std::ptr::null_mut() }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Limited = Limited;

/// `run` where `bytes` at once are refused.
fn without<T>(bytes: usize, run: impl FnOnce() -> T) -> T {
    LIMIT.store(bytes, Relaxed);
    let got = run();
    LIMIT.store(usize::MAX, Relaxed);
    got
}

#[test]
fn regression_a_weight_there_is_no_memory_for_is_an_error() {
    // regression: `vec!`, `to_vec` and the clone of a weight in groups ended the process.
    std::env::set_var("BFI_WEIGHT_LAYOUT", "groups");
    let (rows, n_in) = (1024, 512);
    let mut in_groups = 0;
    for (dtype, block) in [(DType::Q4_K, 256), (DType::Q6_K, 256), (DType::Q8_0, 32), (DType::Q1_0, 128)] {
        let bytes = synthetic_blocks(dtype.ggml_id(), rows * n_in / block, 3).unwrap();
        let (shape, len) = ([rows, n_in], bytes.len());
        // What is refused is the weight's own buffer and nothing smaller.
        let (quant, table) = without(len, || (CpuBackend.upload_quant(&shape, dtype, &bytes), CpuBackend.upload_table(&shape, dtype, &bytes)));
        assert!(quant.is_err(), "{dtype:?} for a matmul");
        assert!(table.is_err(), "{dtype:?} as a table");

        // With the memory back, the same calls work.
        let w = CpuBackend.upload_quant(&shape, dtype, &bytes).unwrap();
        assert_eq!(CpuBackend.upload_table(&shape, dtype, &bytes).unwrap().packed_bytes().unwrap(), &bytes[..], "{dtype:?}");
        if matches!(w.storage, Storage::Interleaved(_)) {
            in_groups += 1;
            let (clone, read) = without(len, || (w.clone(), w.packed_bytes().is_err()));
            assert!(read, "{dtype:?}: its GGUF rows are a new buffer");
            assert_eq!(clone.packed_bytes().unwrap(), &bytes[..], "{dtype:?}: a clone shares the groups");
        }

        // A weight kept in its rows, in the memory of another one, asks for no buffer, and one
        // that does not fit there does.
        let other = synthetic_blocks(dtype.ggml_id(), rows * n_in / block, 4).unwrap();
        let in_memory_of = |spare: Tensor| {
            let mut memory = Tensor::reuse_packed(Some(spare), len)?;
            memory.copy_from_slice(&other);
            CpuBackend.upload_table_vec(&shape, dtype, memory)
        };
        let table = CpuBackend.upload_table(&shape, dtype, &bytes).unwrap();
        let again = without(len, || in_memory_of(table));
        assert_eq!(again.unwrap().packed_bytes().unwrap(), &other[..], "{dtype:?} in a spare one's memory");
        let half = CpuBackend.upload_table(&[rows / 2, n_in], dtype, &bytes[..len / 2]).unwrap();
        let refused = without(len, || in_memory_of(half));
        assert!(refused.is_err(), "{dtype:?}: a spare one of half the size");
    }
    if in_groups == 0 {
        bfi_core::skip_test("no weight is stored in groups here; only GGUF rows were refused");
    }
}
