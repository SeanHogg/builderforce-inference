//! Why an `auto` engine loaded a file on the CPU.

use serde_json::{json, Value};

use crate::errors::EngineError;

/// `BfiModelInfo.fallback`: that there is no GPU to use, or what the GPU loader refused in
/// the file's header, as a code a host can translate and the detail behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fallback {
    /// `gpu_opt_in`, [`NO_GPU`], [`GPU_UNAVAILABLE`], `unsupported_architecture`, else the prefix the refusal has under `webgpu`
    /// (`unsupported_type`, `adapter_refused`, …).
    pub code: &'static str,
    pub detail: String,
}

/// The machine, the browser or this build offers no GPU. That may be all there is to it, but
/// wgpu also finds none when the driver is missing or cannot be loaded.
pub const NO_GPU: &str = "no_gpu";

/// There is a GPU, and it did not open: the detail is its error.
pub const GPU_UNAVAILABLE: &str = "gpu_unavailable";

/// Native K-quant weights retain CPU placement unless the GPU was requested.
pub(crate) const GPU_OPT_IN: &str = "gpu_opt_in";

/// The code of a file whose family the GPU loader does not list.
#[cfg(feature = "webgpu")]
pub const UNSUPPORTED_ARCHITECTURE: &str = "unsupported_architecture";

impl Fallback {
    pub fn to_json(&self) -> Value {
        json!({ "code": self.code, "detail": self.detail })
    }

    /// `cpu`, the error the CPU then gave for the same file, naming the GPU's reason too
    /// unless it is the same one, or there is no GPU.
    pub fn beside(&self, cpu: EngineError) -> EngineError {
        let gpu = match self.code {
            NO_GPU => return cpu,
            _ if cpu.detail() == self.detail => return cpu,
            GPU_UNAVAILABLE => "the GPU did not open",
            GPU_OPT_IN => "auto selected the CPU",
            _ => "the GPU does not take this file",
        };
        cpu.noting(format_args!("{gpu}: {}", self.detail))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{error, Kind};

    #[test]
    fn the_cpus_error_keeps_its_code_and_names_the_gpus_reason_once() {
        let fallback = Fallback { code: "unsupported_type", detail: "tensor a has type Q4_K".into() };
        assert_eq!(fallback.to_json(), json!({ "code": "unsupported_type", "detail": "tensor a has type Q4_K" }));
        let both = fallback.beside(error(Kind::CpuMemoryExceeded, "too big"));
        assert_eq!(both.kind, Kind::CpuMemoryExceeded);
        assert_eq!(both.to_string(), "cpu_memory_exceeded: too big (the GPU does not take this file: tensor a has type Q4_K)");
        let same = error(Kind::AdapterRefused, "tensor a has type Q4_K");
        assert_eq!(fallback.beside(same.clone()), same);
    }
}
