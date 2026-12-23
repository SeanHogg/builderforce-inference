//! Best-effort page locking of resident weights, opt-in: `BFI_MLOCK=1` (or `true` /
//! `on` / `yes`), or [`set_mlock`] from a host's config, which overrides the variable.
//!
//! A backend that copies a model's weights into memory it keeps calls
//! [`lock_if_requested`] on each copy. Locking keeps those pages out of the page file
//! (Windows `VirtualLock`, after growing the working-set minimum it counts against;
//! unix `mlock`, bounded by `RLIMIT_MEMLOCK`). A refusal is not an error, so the model
//! still loads pageable. It is reported once on stderr and counted in [`mlock_report`].
//! wasm32 has nothing to lock and reports every request as unsupported.

use std::io;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

/// 0: follow `BFI_MLOCK`; 1: off; 2: on.
static REQUEST: AtomicU8 = AtomicU8::new(0);
static LOCKED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FIRST_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// Totals of every [`lock_if_requested`] since start-up.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MlockReport {
    pub locked_bytes: u64,
    pub failed_bytes: u64,
    /// The first refusal, as reported.
    pub first_error: Option<String>,
}

/// Turn locking on or off for this process, whatever `BFI_MLOCK` says.
pub fn set_mlock(on: bool) {
    REQUEST.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether weights should be locked: [`set_mlock`], else `BFI_MLOCK`.
pub fn mlock_requested() -> bool {
    match REQUEST.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("BFI_MLOCK").is_ok_and(|v| flag_on(&v)),
    }
}

fn flag_on(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
}

/// What has been locked, and what was refused, so far.
pub fn mlock_report() -> MlockReport {
    MlockReport {
        locked_bytes: LOCKED.load(Ordering::Relaxed),
        failed_bytes: FAILED.load(Ordering::Relaxed),
        first_error: FIRST_ERROR.lock().map(|e| e.clone()).unwrap_or(None),
    }
}

/// Lock `bytes` if locking is requested ([`mlock_requested`]). A refusal is
/// reported (stderr, once per process) and counted, never returned.
pub fn lock_if_requested(bytes: &[u8]) {
    if bytes.is_empty() || !mlock_requested() {
        return;
    }
    match lock_resident(bytes) {
        Ok(()) => {
            LOCKED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        Err(e) => {
            FAILED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            let mut first = FIRST_ERROR.lock().unwrap_or_else(|p| p.into_inner());
            if first.is_none() {
                let msg = format!("could not lock {} bytes of weights: {e}", bytes.len());
                eprintln!("bfi: BFI_MLOCK: {msg} (the weights stay pageable)");
                *first = Some(msg);
            }
        }
    }
}

/// Lock the pages holding `bytes` into RAM, now, whatever the request.
pub fn lock_resident(bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    sys::lock(bytes.as_ptr(), bytes.len())
}

/// `[addr, addr + len)` widened to whole pages: the page-aligned start and length.
#[cfg_attr(not(any(windows, unix)), allow(dead_code))]
fn page_span(addr: usize, len: usize, page: usize) -> (usize, usize) {
    let start = addr / page * page;
    let end = (addr + len).div_ceil(page) * page;
    (start, end - start)
}

/// The page size every supported OS uses at least: a span rounded to it is whole pages.
#[cfg_attr(not(any(windows, unix)), allow(dead_code))]
const PAGE: usize = 4096;

#[cfg(windows)]
mod sys {
    use super::{page_span, PAGE};
    use std::ffi::c_void;
    use std::io;
    use std::sync::Mutex;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessWorkingSetSize(process: *mut c_void, min: *mut usize, max: *mut usize) -> i32;
        fn SetProcessWorkingSetSize(process: *mut c_void, min: usize, max: usize) -> i32;
        fn VirtualLock(addr: *const c_void, size: usize) -> i32;
    }

    /// Growing the working set is read-modify-write: one lock at a time.
    static GROW: Mutex<()> = Mutex::new(());

    pub(super) fn lock(ptr: *const u8, len: usize) -> io::Result<()> {
        let (start, span) = page_span(ptr as usize, len, PAGE);
        let _g = GROW.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: plain Win32 calls on the current process; the out-pointers are
        // locals, and the locked span covers pages of a live allocation (`ptr..+len`).
        unsafe {
            let me = GetCurrentProcess();
            let (mut min, mut max) = (0usize, 0usize);
            if GetProcessWorkingSetSize(me, &mut min, &mut max) == 0 {
                return Err(io::Error::last_os_error());
            }
            // Locked pages count against the minimum working set, so grow it first
            // (the span plus a page of slack for the bookkeeping).
            let grow = span + PAGE;
            if SetProcessWorkingSetSize(me, min + grow, max.max(min + grow) + grow) == 0 {
                return Err(io::Error::last_os_error());
            }
            if VirtualLock(start as *const c_void, span) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

#[cfg(unix)]
mod sys {
    use super::{page_span, PAGE};
    use std::ffi::{c_int, c_void};
    use std::io;

    extern "C" {
        fn mlock(addr: *const c_void, len: usize) -> c_int;
    }

    pub(super) fn lock(ptr: *const u8, len: usize) -> io::Result<()> {
        let (start, span) = page_span(ptr as usize, len, PAGE);
        // SAFETY: `mlock` only pins pages; the span covers a live allocation's pages.
        if unsafe { mlock(start as *const c_void, span) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(not(any(windows, unix)))]
mod sys {
    use std::io;

    pub(super) fn lock(_ptr: *const u8, _len: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "page locking is not available on this target",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_accepts_the_usual_spellings_of_on() {
        for v in ["1", "true", "ON", " yes "] {
            assert!(flag_on(v), "{v}");
        }
        for v in ["", "0", "false", "off", "no", "2"] {
            assert!(!flag_on(v), "{v}");
        }
    }

    #[test]
    fn a_span_is_widened_to_whole_pages() {
        assert_eq!(page_span(4096, 1, 4096), (4096, 4096));
        assert_eq!(page_span(4100, 4096, 4096), (4096, 8192));
        assert_eq!(page_span(0, 8192, 4096), (0, 8192));
    }

    #[test]
    fn an_empty_buffer_locks_trivially() {
        assert!(lock_resident(&[]).is_ok());
    }

    #[cfg(any(windows, unix))]
    #[test]
    fn a_small_buffer_locks_or_reports_an_os_error() {
        let buf = vec![7u8; 3 * PAGE];
        match lock_resident(&buf[1..]) {
            Ok(()) => {}
            // RLIMIT_MEMLOCK / quota refusals are the documented failure mode.
            Err(e) => assert!(e.raw_os_error().is_some(), "{e}"),
        }
        assert!(buf.iter().all(|&b| b == 7), "locking must not touch the bytes");
    }

    #[test]
    fn set_mlock_overrides_the_request_and_off_locks_nothing() {
        set_mlock(false);
        assert!(!mlock_requested());
        let before = mlock_report();
        lock_if_requested(&[1, 2, 3]);
        assert_eq!(mlock_report(), before);
        set_mlock(true);
        assert!(mlock_requested());
        lock_if_requested(&vec![0u8; PAGE]);
        let after = mlock_report();
        assert_eq!(
            after.locked_bytes + after.failed_bytes,
            before.locked_bytes + before.failed_bytes + PAGE as u64
        );
        set_mlock(false);
    }
}
