//! The model on each device, for the probe: loaded as serving loads it, and driven through
//! [`Model`](bfi_models::Model) as serving drives it. The GPU is metered meanwhile, as in every
//! served request: that costs submissions, readbacks and a CPU core.

use std::sync::Arc;

use anyhow::Result;
use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;
use bfi_models::{LoraAdapter, Meter, RequestMeter, SeqState};

use crate::device_choice::{Contender, Contenders, CHUNK_TOKENS, PROBE_CONTEXT};
use crate::engine::device::{host, resident, Placed};
use crate::sample::{sample, SampleParams};

/// How to load the model on each device.
#[derive(Clone, Copy)]
pub(super) struct Loads<'a> {
    pub(super) file: &'a GgufFile,
    pub(super) adapter: Option<&'a Arc<LoraAdapter>>,
    /// The GPU's name in a report: its graphics API.
    pub(super) device: &'a str,
}

impl Loads<'_> {
    fn cpu(&self) -> Result<Placed> {
        host(self.file, Arc::new(CpuBackend), self.adapter.map(|a| &**a))
    }

    pub(super) fn gpu(&self) -> Result<Placed> {
        resident(self.file, self.device, self.adapter.cloned())
    }
}

pub(super) struct TwoDevices<'a> {
    loads: Loads<'a>,
    /// The GPU has memory of its own; else the CPU's copy goes before the GPU's comes.
    both_fit: bool,
    cpu: Option<Candidate>,
    gpu: Option<Candidate>,
}

impl<'a> TwoDevices<'a> {
    pub(super) fn new(loads: Loads<'a>, both_fit: bool) -> Self {
        Self { loads, both_fit, cpu: None, gpu: None }
    }

    /// The CPU's model, where it is still loaded; the GPU's is released.
    pub(super) fn into_cpu(self) -> Option<Placed> {
        self.cpu.map(Candidate::into_placed)
    }

    /// The GPU's model, where a probe loaded it; the CPU's is released.
    pub(super) fn into_gpu(self) -> Option<Placed> {
        self.gpu.map(Candidate::into_placed)
    }
}

impl Contenders for TwoDevices<'_> {
    fn other_cpu_load(&mut self) -> Option<f32> {
        bfi_core::cpu_load()
    }

    fn cpu(&mut self) -> Result<&mut dyn Contender> {
        let candidate = Candidate::new(self.loads.cpu()?)?;
        Ok(self.cpu.insert(candidate))
    }

    fn gpu(&mut self) -> Result<&mut dyn Contender> {
        if !self.both_fit {
            self.cpu = None;
        }
        let candidate = Candidate::new(self.loads.gpu()?)?;
        Ok(self.gpu.insert(candidate))
    }
}

/// A loaded model and the sequence it is measured on.
struct Candidate {
    /// The GPU's, open for the whole measurement. First, so it closes before the rest drops.
    _request: Option<RequestMeter>,
    placed: Placed,
    state: SeqState,
    /// After the last token of `state`.
    logits: Vec<f32>,
}

impl Candidate {
    fn new(placed: Placed) -> Result<Self> {
        let state = placed.model.new_state(PROBE_CONTEXT)?;
        let _request = placed.placement.meter.as_ref().map(Meter::start);
        Ok(Self { _request, placed, state, logits: Vec::new() })
    }

    /// The model alone: the sequence is given back, so serving starts from an empty one.
    fn into_placed(self) -> Placed {
        self.placed
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        let from = self.state.n;
        let pos: Vec<i32> = (from..from + tokens.len()).map(|at| at as i32).collect();
        self.logits = self.placed.model.forward(tokens, &pos, &mut self.state)?.values;
        Ok(())
    }
}

impl Contender for Candidate {
    fn warm_up(&mut self) -> Result<()> {
        self.prefill(CHUNK_TOKENS)?;
        self.decode_step()
    }

    fn prefill(&mut self, tokens: usize) -> Result<()> {
        let vocabulary = self.placed.model.n_vocab().max(1);
        let from = self.state.n;
        let ids: Vec<u32> = (from..from + tokens).map(|at| (at * 7919 % vocabulary) as u32).collect();
        self.feed(&ids)
    }

    fn decode_step(&mut self) -> Result<()> {
        // Greedy, as the default parameters say.
        let next = sample(&self.logits, &[], &SampleParams::default());
        self.feed(&[next])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_choice::{measure, SystemClock};
    use crate::engine::device::toy;

    #[test]
    fn regression_the_gpu_is_measured_metered_as_serving_is() {
        // regression: it was timed without the meter, so it looked faster than it serves.
        if bfi_core::gpu_or_skip(bfi_core::resident::open_native(), "the metered probe test").is_none() {
            return;
        }
        let file = GgufFile::from_bytes("toy.gguf", toy::gguf()).unwrap();
        let mut two = TwoDevices::new(Loads { file: &file, adapter: None, device: "vulkan" }, false);
        assert!(measure(two.gpu().unwrap(), &SystemClock::default()).unwrap().usable());
        // Only one scope can be open: another finds the candidate's, before and after a step.
        let busy_of_another = |placed: &Placed| placed.placement.meter.as_ref().unwrap().start().finish().0;
        assert_eq!(busy_of_another(&two.gpu.as_ref().unwrap().placed), None);

        let placed = two.into_gpu().unwrap();
        // A request served next is measured, wherever the adapter has timestamp queries.
        let measures = std::env::var_os("BFI_REQUIRE_TIMESTAMPS").is_some();
        assert!(busy_of_another(&placed).is_some() || !measures, "the candidate's meter is still open");
    }

    #[test]
    fn a_measured_model_is_handed_on_without_its_sequence() {
        let file = GgufFile::from_bytes("toy.gguf", toy::gguf()).unwrap();
        let mut two = TwoDevices::new(Loads { file: &file, adapter: None, device: "vulkan" }, false);
        let rates = measure(two.cpu().unwrap(), &SystemClock::default()).unwrap();
        assert!(rates.usable(), "{rates:?}");
        let fed = two.cpu.as_ref().unwrap().state.n;
        assert!((2 * CHUNK_TOKENS + 2..=PROBE_CONTEXT).contains(&fed), "{fed} tokens");

        let placed = two.into_cpu().expect("the CPU's model is still loaded");
        assert_eq!(placed.placement.report.device, "cpu");
        // The state of the probe went with it: the model answers for a new one.
        let mut state = placed.model.new_state(4).unwrap();
        assert_eq!(state.n, 0);
        placed.model.forward(&[1], &[0], &mut state).unwrap();
    }
}
