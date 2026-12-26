//! The estimate of every family `BfiEngine` streams against the shape its load plans with.

use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_models::{kv_plan, streamed_architectures, StreamBackend, StreamLoader};

use super::header_fixture::header;
use super::*;

#[test]
fn regression_the_estimate_and_the_load_keep_the_same_in_every_family() {
    // regression: the recurrent state was a formula of its own here, beside the load's.
    const CTX: usize = 512;
    for arch in streamed_architectures(StreamBackend::Cpu) {
        let header = header(arch, [8, 64, 4, 2, 32], None);
        let load = StreamLoader::new(Arc::new(CpuBackend), &header).unwrap().sequence_shape();
        for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let fit = FitShape::from_header_as(&header, CTX, kv_dtype).unwrap();
            assert_eq!(fit.kv_cache_bytes(), CTX as u64 * kv_plan::kv_bytes_per_token_as(&load.kv, kv_dtype), "{arch} {kv_dtype:?}");
            assert_eq!(fit.recurrent_bytes(), load.recurrent_bytes, "{arch}");
            assert_eq!(fit.full_attn_layers + fit.delta_net_layers, 8, "{arch}");
            assert_eq!(fit.delta_net_layers > 0, fit.recurrent_bytes() > 0, "{arch}");
        }
    }
}
