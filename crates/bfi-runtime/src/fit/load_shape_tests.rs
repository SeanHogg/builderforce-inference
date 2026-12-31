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
        let (header, layers) = match arch {
            "mamba" => (mamba_header(), 1),
            _ => (header(arch, [8, 64, 4, 2, 32], None), 8),
        };
        let load = StreamLoader::new(Arc::new(CpuBackend), &header).unwrap().sequence_shape();
        for kv_dtype in [DType::F32, DType::F16, DType::Q8_0] {
            let fit = FitShape::from_header_as(&header, CTX, kv_dtype).unwrap();
            assert_eq!(fit.kv_cache_bytes(), CTX as u64 * kv_plan::kv_bytes_per_token_as(&load.kv, kv_dtype), "{arch} {kv_dtype:?}");
            assert_eq!(fit.recurrent_bytes(), load.recurrent_bytes, "{arch}");
            assert_eq!(fit.full_attn_layers + fit.delta_net_layers, layers, "{arch}");
            assert_eq!(fit.delta_net_layers > 0, fit.recurrent_bytes() > 0, "{arch}");
        }
    }
}

#[path = "../../../bfi-models/src/mamba/fixture.rs"]
mod mamba_fixture;

fn mamba_header() -> bfi_gguf::ModelHeader {
    let (meta, tensors) = mamba_fixture::parts(false);
    let bytes = bfi_gguf::writer::write_gguf(&meta, &tensors).unwrap();
    bfi_gguf::ModelHeader::from_bytes(&bytes).unwrap()
}

#[test]
fn regression_native_mamba_budget_is_fixed_recurrent_state_with_no_kv_rows() {
    let header = mamba_header();
    for ctx in [1, 64] {
        for dtype in [DType::F32, DType::Q8_0] {
            let fit = FitShape::from_header_as(&header, ctx, dtype).unwrap();
            assert_eq!(fit.kv_cache_bytes(), 0);
            assert_eq!(fit.recurrent_bytes(), 4 * 8 * (3 - 1 + 2));
            assert_eq!((fit.full_attn_layers, fit.delta_net_layers), (0, 1));
            assert!(fit.activations_bytes() > 0);
        }
    }
}
