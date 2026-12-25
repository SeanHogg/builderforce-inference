//! `BFI_WEIGHT_LAYOUT=gguf` in a process of its own: the variable is read once.

use bfi_core::{Backend, CpuBackend, DType, Storage};
use bfi_gguf::{synthetic_blocks, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

#[test]
fn regression_gguf_leaves_every_weight_in_its_gguf_rows() {
    std::env::set_var("BFI_WEIGHT_LAYOUT", "gguf");
    for (id, dtype, block) in [(TYPE_Q4_K, DType::Q4_K, 256), (TYPE_Q6_K, DType::Q6_K, 256), (TYPE_Q8_0, DType::Q8_0, 32)] {
        let bytes = synthetic_blocks(id, 32 * 512 / block, 3).unwrap();
        let w = CpuBackend.upload_quant(&[32, 512], dtype, &bytes).unwrap();
        match &w.storage {
            Storage::Quant { bytes: stored, .. } => assert_eq!(stored, &bytes, "{dtype:?}"),
            other => panic!("{dtype:?} is not in GGUF rows: {other:?}"),
        }
    }
}
