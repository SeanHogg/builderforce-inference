//! Which device is faster for a workload, from the speeds a probe measured.

use serde::{Deserialize, Serialize};

/// How much faster the GPU must be to be chosen (estimated).
pub const GPU_MARGIN: f64 = 1.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChosenDevice {
    Cpu,
    Gpu,
}

/// The tokens of a typical request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Workload {
    pub prompt: usize,
    pub output: usize,
}

impl Default for Workload {
    /// Estimated, for a host that has no averages of its own requests yet.
    fn default() -> Self {
        Self { prompt: 1024, output: 256 }
    }
}

/// One device's speeds, in tokens per second.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rates {
    pub prefill: f64,
    pub decode: f64,
}

impl Rates {
    pub fn usable(&self) -> bool {
        [self.prefill, self.decode].into_iter().all(|rate| rate.is_finite() && rate > 0.0)
    }

    /// The time `workload` takes, `None` when the rates cannot say.
    fn seconds(&self, workload: Workload) -> Option<f64> {
        // At least one token each, so no workload takes no time.
        let time = workload.prompt.max(1) as f64 / self.prefill + workload.output.max(1) as f64 / self.decode;
        Some(time).filter(|time| self.usable() && time.is_finite())
    }
}

/// What a probe measured.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeRates {
    pub cpu: Rates,
    pub gpu: Rates,
}

impl std::fmt::Display for ProbeRates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { cpu, gpu } = self;
        write!(
            f,
            "GPU {:.1} and CPU {:.1} prompt tokens/s, GPU {:.1} and CPU {:.1} generated tokens/s",
            gpu.prefill, cpu.prefill, gpu.decode, cpu.decode
        )
    }
}

/// The device for `workload`, and why. A device without usable rates never wins; when
/// neither has any, it is the CPU.
pub fn decide(rates: &ProbeRates, workload: Workload) -> (ChosenDevice, String) {
    match (rates.cpu.seconds(workload), rates.gpu.seconds(workload)) {
        (_, None) => (ChosenDevice::Cpu, "probe: the GPU gave no usable speed".into()),
        (None, Some(_)) => (ChosenDevice::Gpu, "probe: the CPU gave no usable speed".into()),
        (Some(cpu), Some(gpu)) if gpu * GPU_MARGIN <= cpu => {
            (ChosenDevice::Gpu, format!("probe: {:.1}x faster than CPU", cpu / gpu))
        }
        (Some(cpu), Some(gpu)) if gpu <= cpu => {
            (ChosenDevice::Cpu, format!("probe: the GPU is only {:.2}x as fast, {GPU_MARGIN}x is needed", cpu / gpu))
        }
        (Some(cpu), Some(gpu)) => (ChosenDevice::Cpu, format!("probe: CPU is {:.1}x faster", gpu / cpu)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ChosenDevice::{Cpu, Gpu};

    fn rates(cpu: (f64, f64), gpu: (f64, f64)) -> ProbeRates {
        let rates = |(prefill, decode)| Rates { prefill, decode };
        ProbeRates { cpu: rates(cpu), gpu: rates(gpu) }
    }

    #[test]
    fn the_gpu_wins_only_beyond_the_margin() {
        for (gpu, device, reason) in [
            (140.0, Gpu, "probe: 1.4x faster than CPU"),
            (115.1, Gpu, "probe: 1.2x faster than CPU"),
            (114.9, Cpu, "probe: the GPU is only 1.15x as fast, 1.15x is needed"),
            (100.0, Cpu, "probe: the GPU is only 1.00x as fast, 1.15x is needed"),
            (50.0, Cpu, "probe: CPU is 2.0x faster"),
        ] {
            let decided = decide(&rates((100.0, 100.0), (gpu, gpu)), Workload::default());
            assert_eq!(decided, (device, reason.to_string()), "{gpu} tokens/s");
        }
    }

    #[test]
    fn the_workload_decides_between_a_fast_prefill_and_a_fast_decode() {
        // The GPU reads ten times as fast and writes half as fast.
        let measured = rates((100.0, 20.0), (1000.0, 10.0));
        assert_eq!(decide(&measured, Workload { prompt: 4096, output: 64 }).0, Gpu);
        assert_eq!(decide(&measured, Workload { prompt: 64, output: 512 }).0, Cpu);
    }

    #[test]
    fn a_device_without_a_usable_rate_never_wins() {
        let good = (100.0, 100.0);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE] {
            for broken in [(bad, 1e6), (1e6, bad)] {
                assert_eq!(decide(&rates(good, broken), Workload::default()).0, Cpu, "GPU {broken:?}");
                assert_eq!(decide(&rates(broken, good), Workload::default()).0, Gpu, "CPU {broken:?}");
                assert_eq!(decide(&rates(broken, broken), Workload::default()).0, Cpu, "both {broken:?}");
            }
        }
    }

    #[test]
    fn an_empty_workload_still_has_an_answer() {
        assert_eq!(decide(&rates((1.0, 1.0), (2.0, 2.0)), Workload { prompt: 0, output: 0 }).0, Gpu);
    }
}
