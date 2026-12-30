//! What a host is told when the GPU fails: the message starts with the code it branches on.

use anyhow::Error;
use bfi_core::resident::ResidentError;

use crate::gpu_codes::gpu_code;

/// A GPU failure under its code (`crate::gpu_codes`): `<code>: <what happened>`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{code}: {message}")]
pub struct GpuFailure {
    pub code: &'static str,
    pub message: String,
}

/// The model's one sequence is still held by an earlier request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("this GPU model holds one sequence at a time, and it is in use")]
pub struct SlotBusy;

/// `e` as a [`GpuFailure`], when what caused it has a code; else `e` as it is.
pub(super) fn coded(e: Error) -> Error {
    let code = e.chain().find_map(|cause| gpu_code(cause.downcast_ref::<ResidentError>()?));
    match code {
        Some(code) => GpuFailure { code, message: e.to_string() }.into(),
        None => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_codes::{GPU_OUT_OF_MEMORY, WEBGPU_UNAVAILABLE};

    #[test]
    fn a_gpu_failure_leads_with_its_code() {
        let lost = coded(ResidentError::DeviceLost("reset".into()).into());
        assert_eq!(lost.to_string(), "webgpu_unavailable: the GPU device was lost (reset)");
        assert_eq!(lost.downcast_ref::<GpuFailure>().unwrap().code, WEBGPU_UNAVAILABLE);
        let full = coded(ResidentError::OutOfMemory("forward: heap".into()).into());
        assert_eq!(full.downcast_ref::<GpuFailure>().unwrap().code, GPU_OUT_OF_MEMORY);
    }

    #[test]
    fn an_error_without_a_code_is_left_alone() {
        assert_eq!(coded(anyhow::anyhow!("context_exceeded: 9 > 8")).to_string(), "context_exceeded: 9 > 8");
        let readback = coded(ResidentError::Readback("map".into()).into());
        assert!(readback.downcast_ref::<ResidentError>().is_some(), "{readback}");
    }
}
