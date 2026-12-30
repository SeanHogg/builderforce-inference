//! The codes a GPU failure's message starts with (`<code>: <what happened>`). Hosts branch on
//! them, so they are contract: `bfi-engine`'s error kinds and the errors of a GPU model
//! behind [`crate::Model`] both take them from here.

/// No GPU to use, or its device was lost.
pub const WEBGPU_UNAVAILABLE: &str = "webgpu_unavailable";
/// The GPU's memory was full. It may fit later, or on the CPU now.
pub const GPU_OUT_OF_MEMORY: &str = "gpu_out_of_memory";
/// A tensor type the GPU path cannot run.
pub const UNSUPPORTED_TYPE: &str = "unsupported_type";
/// A matrix over the device's largest buffer.
pub const GPU_BUFFER_LIMIT: &str = "gpu_buffer_limit";

/// The code `e` has wherever it happens; `None` when that depends on what was being done.
#[cfg(feature = "webgpu")]
pub fn gpu_code(e: &bfi_core::resident::ResidentError) -> Option<&'static str> {
    use bfi_core::resident::ResidentError as E;
    match e {
        E::DeviceLost(_) => Some(WEBGPU_UNAVAILABLE),
        E::OutOfMemory(_) => Some(GPU_OUT_OF_MEMORY),
        E::UnsupportedType { .. } => Some(UNSUPPORTED_TYPE),
        E::BufferLimit { .. } => Some(GPU_BUFFER_LIMIT),
        E::BadShape { .. } | E::Readback(_) | E::Allocation(_) => None,
    }
}
