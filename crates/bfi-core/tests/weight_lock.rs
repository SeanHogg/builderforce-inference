//! `BFI_MLOCK` on a weight of any storage, in a process of its own: the counts are global.

use bfi_core::{Backend, CpuBackend, DType};
use bfi_gguf::{mlock_report, set_mlock, synthetic_blocks, TYPE_Q4_K};

#[test]
fn regression_a_weight_is_locked_once_and_released_with_its_buffer() {
    // An interleaved weight (where the CPU has a layout) locks its own buffer, as GGUF rows do.
    set_mlock(true);
    let (n_out, n_in) = (256, 1024);
    let bytes = synthetic_blocks(TYPE_Q4_K, n_out * n_in / 256, 3).unwrap();
    let w = CpuBackend.upload_quant(&[n_out, n_in], DType::Q4_K, &bytes).unwrap();
    let r = mlock_report();
    if r.failed_bytes > 0 {
        // A refused lock (RLIMIT_MEMLOCK) is reported, and the weight still loads.
        assert!(r.first_error.is_some() && r.locked_bytes == 0);
    } else {
        // Whole pages inside one buffer of the weight's size.
        assert!(r.locked_bytes > 0 && r.locked_bytes <= bytes.len() as u64 + 64, "{} locked", r.locked_bytes);
    }
    let copy = w.clone();
    assert_eq!(mlock_report().locked_bytes, r.locked_bytes, "a clone locks nothing");
    // Groups are shared with a clone, GGUF rows are not.
    drop(w);
    assert_eq!(copy.packed_bytes().unwrap(), &bytes[..], "the clone keeps its bytes");
    drop(copy);
    assert_eq!(mlock_report().released_bytes, r.locked_bytes, "released with the buffer");
}
