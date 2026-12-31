//! The machine a model is measured or planned on: its CPU, how much of that is in use, and
//! the memory a model may take.

use sysinfo::{CpuRefreshKind, System, MINIMUM_CPU_UPDATE_INTERVAL};

mod commit;
mod trim;

pub use trim::return_freed_memory;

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

/// The memory this process can have: the machine's, or that of the container it runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Memory {
    total: u64,
    /// `None` when the system does not say.
    available: Option<u64>,
}

impl Memory {
    fn now() -> Self {
        let mut system = System::new();
        system.refresh_memory();
        let machine = Self { total: system.total_memory(), available: said(system.available_memory()) };
        let machine = machine.promised(commit::left_bytes());
        machine.inside(system.cgroup_limits().map(|group| (group.total_memory, group.rss)))
    }

    /// No more available than the `left` bytes the system can still promise to programs, where it
    /// has a limit for that: RAM that is free is refused to a program once others were promised it.
    fn promised(self, left: Option<u64>) -> Self {
        let available = match (self.available, left) {
            (Some(free), Some(left)) => Some(free.min(left)),
            (free, left) => free.or(left),
        };
        Self { available, ..self }
    }

    /// The lower of the machine's figures and those of a Linux control group: its limit, and what
    /// its processes hold. The files the system keeps for the group are not counted as held, since
    /// it drops them when a process needs the memory: a model file read once would fill the group.
    /// Nor are its tmpfs files and kernel memory, which it cannot drop: `rss` has neither.
    fn inside(self, group: Option<(u64, u64)>) -> Self {
        let Some((limit, held)) = group else { return self };
        let left = limit.saturating_sub(held);
        Self { total: self.total.min(limit), available: Some(self.available.map_or(left, |bytes| bytes.min(left))) }
    }
}

/// The system's memory, or the container's: more than any program can have.
pub fn total_memory_bytes() -> u64 {
    Memory::now().total
}

/// Three quarters of [`total_memory_bytes`]: what a model may plan to take of it.
pub fn memory_budget_bytes() -> u64 {
    (total_memory_bytes() as f64 * 0.75) as u64
}

/// The memory a program can take now without another being swapped out: what is free, and what
/// the system holds only to save reading a file again (Linux's `MemAvailable`), inside the
/// container's limit if there is one. `None` when the system does not say.
///
/// Windows promises programs no more than its RAM and page file hold together, and counts what they
/// ask for, used or not. There it is the lower of the free RAM and what is left of that.
///
/// On macOS the figure is too high: `sysinfo` also counts the pages that programs use now
/// ("active"), and has no figure between that and the free pages alone, which are few on any Mac.
pub fn available_memory_bytes() -> Option<u64> {
    Memory::now().available
}

/// Whether [`available_memory_bytes`] is good enough to fill the memory by: not on macOS, as said
/// there. Linux has an exception that is not seen here: in a control group, tmpfs files and kernel
/// memory count as free, and a `MemoryMax` that systemd sets may be missed. There a stated size
/// for the experts (`expertMemory`, `BFI_EXPERT_MEMORY`) keeps a model inside the group's limit.
pub const AVAILABLE_MEMORY_IS_EXACT: bool = !cfg!(target_os = "macos");

/// `sysinfo` gives 0 for a figure it could not read.
fn said(bytes: u64) -> Option<u64> {
    (bytes > 0).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memory_figure_nobody_gave_is_none_and_not_zero() {
        assert_eq!((said(0), said(1)), (None, Some(1)));
    }

    #[test]
    fn a_container_has_what_its_limit_leaves_and_never_more_than_the_machine() {
        let machine = Memory { total: 64, available: Some(40) };
        assert_eq!(machine.inside(None), machine);
        assert_eq!(machine.inside(Some((16, 6))), Memory { total: 16, available: Some(10) });
        assert_eq!(machine.inside(Some((64, 1))), machine, "a group without a limit has the machine's");
        assert_eq!(machine.inside(Some((16, 20))).available, Some(0), "full, which is not unknown");
        let silent = Memory { available: None, ..machine };
        assert_eq!(silent.inside(Some((16, 6))).available, Some(10));
    }

    #[test]
    fn regression_no_more_is_available_than_the_system_still_promises() {
        // regression: Windows had RAM free and nothing left to promise, and a load planned on it.
        let machine = Memory { total: 64, available: Some(40) };
        assert_eq!(machine.promised(Some(25)), Memory { total: 64, available: Some(25) });
        assert_eq!(machine.promised(Some(60)), machine, "a page file is not memory");
        assert_eq!(machine.promised(None), machine, "a system without such a limit");
        assert_eq!(Memory { available: None, ..machine }.promised(Some(25)).available, Some(25));
    }

    #[test]
    fn the_load_is_a_share_and_a_name_is_never_blank() {
        assert!(cpu_load().is_none_or(|load| (0.0..=1.0).contains(&load)));
        assert!(cpu_name().is_none_or(|name| !name.trim().is_empty()));
    }
}
