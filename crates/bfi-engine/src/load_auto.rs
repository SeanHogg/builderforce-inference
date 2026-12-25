//! The load of an `auto` engine that has a GPU ([`Device::Auto`](crate::Device)): the
//! file's header decides its backend before any weight is placed, so the source is read
//! once. A file the GPU loader refuses there goes to the CPU, under the CPU's memory rules,
//! and the model's info says why ([`Fallback`]).

use std::sync::Arc;

use bfi_core::resident::Gpu;
use bfi_gguf::{ModelHeader, StreamedTensor};
use bfi_models::LoraAdapter;

use crate::errors::EngineError;
use crate::fallback::Fallback;
use crate::host::HostProfile;
use crate::load_gpu::GpuSink;
use crate::load_host::CpuSink;
use crate::loader::{LoadOptions, Loaded};
use crate::stream::{pump, ByteSource, TensorSink};
use crate::support::AdapterInfo;

struct AutoSink<'a> {
    gpu: GpuSink<'a>,
    cpu: CpuSink,
    decided: bool,
    /// Set when the header went to the CPU.
    fallback: Option<Fallback>,
}

impl TensorSink for AutoSink<'_> {
    async fn accept(&mut self, header: &ModelHeader, done: Vec<StreamedTensor>) -> Result<(), EngineError> {
        if !self.decided {
            self.decided = true;
            self.fallback = self.gpu.refusal(header);
        }
        match &self.fallback {
            None => self.gpu.accept(header, done).await,
            Some(why) => self.cpu.accept(header, done).await.map_err(|e| why.beside(e)),
        }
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
        gpu: GpuSink::new(gpu, adapter, lora.clone()),
        cpu: CpuSink::new(profile, &opts, lora),
        decided: false,
        fallback: None,
    };
    pump(source, total_bytes, on_progress, &mut sink).await?;
    let AutoSink { gpu, cpu, fallback, .. } = sink;
    let Some(why) = fallback else {
        return gpu.finish(opts).await;
    };
    let mut loaded = cpu.finish(opts).map_err(|e| why.beside(e))?;
    loaded.fallback = Some(why);
    Ok(loaded)
}
