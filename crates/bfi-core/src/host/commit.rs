//! What the system can still promise to programs. `sysinfo` has no figure for it: its swap on
//! Windows is what is promised beyond the size of the RAM, so it is 0 while less than that is.

/// The bytes this process can still ask for, where the system has a limit on what it promises.
#[cfg(windows)]
pub(super) fn left_bytes() -> Option<u64> {
    /// `MEMORYSTATUSEX`, all of which the system fills in.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct Status {
        size: u32,
        load_percent: u32,
        total_ram: u64,
        free_ram: u64,
        /// The limit on what is promised, of the system or of this process if that is lower.
        promised_most: u64,
        promised_left: u64,
        /// The address space, its free part, and a field that is always zero.
        rest: [u64; 3],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }

    let mut status = Status { size: std::mem::size_of::<Status>() as u32, ..Status::default() };
    // SAFETY: `status` has the layout of MEMORYSTATUSEX, says its size, and outlives the call.
    let filled = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    filled.then_some(status.promised_left)
}

#[cfg(not(windows))]
pub(super) fn left_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn windows_has_a_limit_and_this_process_is_inside_it() {
        assert_eq!(super::left_bytes().is_some_and(|left| left > 0), cfg!(windows));
    }
}
