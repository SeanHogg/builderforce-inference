//! GGUF v2/v3 reader and GGML type registry.
//!
//! Type layouts (including PrismML `PQ2_0` / `PTQ1_0`) live in [`types`] so
//! `bfi fit` can size a file from the header alone. Adding a GGML type means
//! adding one table row in `types/mod.rs` and one file in `types/`.
//!
//! Bytes come from a [`ByteSource`] (mmap natively, owned on wasm32) or arrive
//! incrementally through [`TensorStream`] (browser `ReadableStream`).

mod error;
mod f16;
mod file;
mod header;
mod header_buf;
mod header_cursor;
#[cfg(test)]
mod hostile_tests;
mod le;
mod mlock;
mod parsed_size;
mod part_name;
mod parts;
#[cfg(not(target_arch = "wasm32"))]
mod read_at;
mod skip_test;
mod source;
mod split;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod split_tests;
mod stream;
mod tensor_index;
#[cfg(not(target_arch = "wasm32"))]
mod tensor_reader;
#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
mod types;
mod wide_range;
pub mod writer;

pub use error::{GgufError, Result};
#[cfg(target_arch = "aarch64")]
pub use f16::f16x4;
pub use f16::{bf16_to_f32, f16_le_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_f16_le};
pub use file::GgufFile;
pub use le::{f32s_from_le, le_bytes_of, LeWord};
pub use mlock::{
    lock_if_requested, lock_resident, mlock_report, mlock_requested, set_mlock, MlockGuard, MlockReport,
};
pub use part_name::{model_files, model_name, PartName};
pub use skip_test::skip_test;
pub use source::ByteSource;
pub use stream::{StreamedTensor, TensorStream};
pub use tensor_index::TensorIndex;
#[cfg(not(target_arch = "wasm32"))]
pub use tensor_reader::TensorReader;
pub use wide_range::read_room;
pub use header::{
    align_up, MetaValue, ModelHeader, TensorInfo, DEFAULT_ALIGNMENT, GGUF_MAGIC, HEADER_HINT_BYTES,
};
pub use types::{
    dequant_bf16, dequant_f16, dequant_f32, dequant_q4_0, dequant_q4_k, dequant_q5_0, dequant_q5_k,
    dequant_q6_k, dequant_q8_0, dequant_tensor, dequantize_row_pq2_0, dequantize_row_ptq1_0, dequantize_row_q1_0,
    get_scale_min_k4, lookup_type, quantize_row_pq2_0, quantize_row_q1_0, require_type,
    pq2_0_codes, ptq1_0_codes, q1_0_codes, q5_0_codes, q8_0_codes, unpack_q4_k, unpack_q5_k, unpack_q6_k,
    synthetic_blocks, synthetic_floats, type_by_name, unpack_scale_min_k4, vec_dot_pq2_0, vec_dot_ptq1_0, vec_dot_q1_0,
    vec_dot_q4_0, vec_dot_q4_k, vec_dot_q5_0, vec_dot_q5_k, vec_dot_q6_k, vec_dot_q8_0, GgmlType, HeldAs, TYPES,
    CodesFn, KBlock, KUnpackFn, BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, BLOCK_Q1_0_BYTES,
    BLOCK_Q4_K_BYTES, BLOCK_Q5_0_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK1_0, QK8_0, QK_K,
    QK_PQ2_0, QK_PTQ1_0,
    TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_0, TYPE_Q4_K,
    TYPE_Q5_0, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0,
};
