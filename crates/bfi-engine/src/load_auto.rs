//! The load of an `auto` engine that has a GPU ([`Device::Auto`](crate::Device)): the
//! file's header decides its backend before any weight is placed, so the source is read
//! once. A file the GPU loader refuses there goes to the CPU, under the CPU's memory rules,
//! and the model's info says why ([`CpuSink::instead`]).

use std::sync::Arc;

use bfi_core::resident::Gpu;
use bfi_gguf::{ModelHeader, StreamedTensor};
use bfi_models::LoraAdapter;

use crate::errors::EngineError;
use crate::host::HostProfile;
use crate::load_gpu::GpuSink;
use crate::load_host::CpuSink;
use crate::load_options::LoadOptions;
use crate::loader::Loaded;
use crate::stream::{read_model, ByteSource, TensorSink};
use crate::support::AdapterInfo;

struct AutoSink<'a> {
    gpu: GpuSink<'a>,
    /// Has the file once its `instead` is set.
    cpu: CpuSink,
    decided: bool,
    /// A draft follows a GPU target here. No CPU redirect is permitted.
    is_draft: bool,
}

impl AutoSink<'_> {
    fn on_cpu(&self) -> bool {
        self.cpu.instead.is_some()
    }
}

impl TensorSink for AutoSink<'_> {
    async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if !self.decided {
            self.decided = true;
            let refusal = self.gpu.refusal(header);
            #[cfg(not(target_family = "wasm"))]
            let refusal = match refusal {
                Some(reason) => Some(reason),
                None => {
                    let opt_in = self.gpu.opt_in(header);
                    if let (true, Some(reason)) = (self.is_draft, &opt_in) {
                        return Err(crate::errors::error(crate::errors::Kind::UnsupportedType, &reason.detail));
                    }
                    opt_in
                }
            };
            // A refused draft still visits the GPU loader to report its original
            // error and device-specific advice. Only targets may fall back to CPU.
            if !self.is_draft {
                self.cpu.instead = refusal;
            }
        }
        if self.on_cpu() {
            self.cpu.accept(header, done).await
        } else {
            self.gpu.accept(header, done).await
        }
    }

    /// Before the choice: the CPU keeps it for a file that comes to it.
    #[cfg(not(target_arch = "wasm32"))]
    fn opened(&mut self, file: &Arc<bfi_gguf::GgufFile>) {
        self.cpu.opened(file);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wants(&self, name: &str) -> bool {
        !self.on_cpu() || self.cpu.wants(name)
    }
}

pub async fn load(
    (gpu, adapter): (&Gpu, &AdapterInfo),
    profile: &HostProfile,
    source: &mut impl ByteSource,
    total_bytes: f64,
    on_progress: &mut dyn FnMut(f64, f64),
    opts: LoadOptions,
    lora: Option<Arc<LoraAdapter>>,
) -> Result<Loaded, EngineError> {
    let mut sink = AutoSink {
        gpu: GpuSink::new(gpu, adapter, &opts, lora.clone()),
        cpu: CpuSink::new(profile, &opts, lora),
        decided: false,
        is_draft: opts.is_draft,
    };
    let read = read_model(source, opts.model_path.as_deref(), total_bytes, on_progress, &mut sink).await;
    if sink.on_cpu() {
        return read.and_then(|()| sink.cpu.finish()).map_err(EngineError::on_cpu);
    }
    read?;
    sink.gpu.finish(opts).await
}
