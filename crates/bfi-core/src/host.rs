//! The machine a model is measured or planned on: its CPU, how much of that is in use, and
//! the memory a model may take.

use sysinfo::{CpuRefreshKind, System, MINIMUM_CPU_UPDATE_INTERVAL};

/// The CPU's name as its maker gives it; `None` when the system does not say.
pub fn cpu_name() -> Option<String> {
    let mut system = System::new();
    system.refresh_cpu_list(CpuRefreshKind::nothing());
    system.cpus().first().map(|cpu| cpu.brand().to_string()).filter(|name| !name.trim().is_empty())
}

/// The share of the whole CPU in use, 0 to 1, over a fifth of a second in which the calling
/// thread sleeps: what others use, when this process has nothing else to do. `None` when the
/// system does not say.
pub fn cpu_load() -> Option<f32> {
    let mut system = System::new();
    system.refresh_cpu_usage();
    std::thread::sleep(MINIMUM_CPU_UPDATE_INTERVAL);
    system.refresh_cpu_usage();
    let load = system.global_cpu_usage() / 100.0;
    (!system.cpus().is_empty() && load.is_finite()).then(|| load.clamp(0.0, 1.0))
}

/// Three quarters of the system's memory: what a model may plan to take of it.
pub fn memory_budget_bytes() -> u64 {
    let mut system = System::new();
    system.refresh_memory();
    (system.total_memory() as f64 * 0.75) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_load_is_a_share_and_a_name_is_never_blank() {
        assert!(cpu_load().is_none_or(|load| (0.0..=1.0).contains(&load)));
        assert!(cpu_name().is_none_or(|name| !name.trim().is_empty()));
    }
}
