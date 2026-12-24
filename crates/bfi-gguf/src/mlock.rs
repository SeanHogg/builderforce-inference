//! Best-effort page locking of resident weights, opt-in: `BFI_MLOCK=1` (or `true` /
//! `on` / `yes`), or [`set_mlock`] from a host's config, which overrides the variable.
//!
//! A backend that copies a model's weights into memory it keeps calls
//! [`lock_if_requested`] on each copy and keeps the returned [`MlockGuard`] with it.
//! The guard unlocks on drop, so reloading a model never leaks locked quota.
//!
//! Locking keeps the pages out of the page file:
//! - Windows: `VirtualLock`, after growing the working-set minimum it counts against.
//!   The guard gives the growth back.
//! - unix: `mlock`, bounded by `RLIMIT_MEMLOCK`.
//!
//! Only the whole pages inside the buffer are locked, so two buffers never share a
//! locked page, and one buffer's unlock never unpins another's.
//!
//! A refusal is not an error, so the model still loads pageable. It is reported once
//! on stderr and counted in [`mlock_report`]. wasm32 has nothing to lock and reports
//! every request as unsupported.

use std::io;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

/// 0: follow `BFI_MLOCK`; 1: off; 2: on.
static REQUEST: AtomicU8 = AtomicU8::new(0);
static LOCKED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FIRST_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// Totals of every lock since start-up, in bytes of whole pages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MlockReport {
    /// Ever locked (live = `locked_bytes − released_bytes`).
    pub locked_bytes: u64,
    /// Unlocked again by dropped [`MlockGuard`]s.
    pub released_bytes: u64,
    /// Requested by [`lock_if_requested`] and refused.
    pub failed_bytes: u64,
    /// The first refusal, as reported.
    pub first_error: Option<String>,
}

/// A locked span of whole pages; dropping it unlocks them (and, on Windows, shrinks the
/// working-set minimum by what the lock grew it).
#[derive(Debug)]
pub struct MlockGuard {
    start: usize,
    span: usize,
}

impl MlockGuard {
    /// Bytes of the whole pages this guard holds locked (0 for a buffer smaller than a
    /// page).
    pub fn locked_len(&self) -> usize {
        self.span
    }
}

impl Drop for MlockGuard {
    fn drop(&mut self) {
        if self.span == 0 {
            return;
        }
        if let Err(e) = sys::unlock(self.start, self.span) {
            eprintln!("bfi: BFI_MLOCK: could not unlock {} bytes of weights: {e}", self.span);
            return;
        }
        RELEASED.fetch_add(self.span as u64, Ordering::Relaxed);
    }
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

/// What has been locked, released and refused, so far.
pub fn mlock_report() -> MlockReport {
    MlockReport {
        locked_bytes: LOCKED.load(Ordering::Relaxed),
        released_bytes: RELEASED.load(Ordering::Relaxed),
        failed_bytes: FAILED.load(Ordering::Relaxed),
        first_error: FIRST_ERROR.lock().unwrap_or_else(|p| p.into_inner()).clone(),
    }
}

/// Lock `bytes` if locking is requested ([`mlock_requested`]); keep the guard as long
/// as the bytes. A refusal is reported (stderr, once per process) and counted, never
/// returned.
pub fn lock_if_requested(bytes: &[u8]) -> Option<MlockGuard> {
    if bytes.is_empty() || !mlock_requested() {
        return None;
    }
    match lock_resident(bytes) {
        Ok(g) => Some(g),
        Err(e) => {
            FAILED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            let mut first = FIRST_ERROR.lock().unwrap_or_else(|p| p.into_inner());
            if first.is_none() {
                let msg = format!("could not lock {} bytes of weights: {e}", bytes.len());
                eprintln!("bfi: BFI_MLOCK: {msg} (the weights stay pageable)");
                *first = Some(msg);
            }
            None
        }
    }
}

/// Lock the whole pages inside `bytes` into RAM, now, whatever the request.
///
/// The guard must not outlive `bytes`: dropping it unlocks the address range it
/// recorded, which by then could belong to another allocation. Store it beside the
/// buffer and drop it first (`bfi_core::Storage::Quant` declares `pin` before `bytes`).
pub fn lock_resident(bytes: &[u8]) -> io::Result<MlockGuard> {
    let (start, span) = inner_pages(bytes.as_ptr() as usize, bytes.len(), sys::page_size());
    if span > 0 {
        sys::lock(start, span)?;
        LOCKED.fetch_add(span as u64, Ordering::Relaxed);
    }
    Ok(MlockGuard { start, span })
}

/// The whole pages inside `[addr, addr + len)`: the page-aligned start and length
/// (length 0 when no page fits). Rounding inward means a lock never covers a page
/// another buffer shares.
#[cfg_attr(not(any(windows, unix)), allow(dead_code))]
fn inner_pages(addr: usize, len: usize, page: usize) -> (usize, usize) {
    let start = addr.div_ceil(page) * page;
    let end = (addr + len) / page * page;
    (start, end.saturating_sub(start))
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::io;
    use std::sync::Mutex;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessWorkingSetSize(process: *mut c_void, min: *mut usize, max: *mut usize) -> i32;
        fn SetProcessWorkingSetSize(process: *mut c_void, min: usize, max: usize) -> i32;
        fn VirtualLock(addr: *const c_void, size: usize) -> i32;
        fn VirtualUnlock(addr: *const c_void, size: usize) -> i32;
    }

    /// Every Windows target bfi builds for (x64, arm64) uses 4 KiB pages for ordinary
    /// allocations; `VirtualLock` also locks any page the range touches, so a larger
    /// page would only make the inward rounding conservative.
    pub(super) fn page_size() -> usize {
        4096
    }

    /// Resizing the working set is read-modify-write: one change at a time.
    static RESIZE: Mutex<()> = Mutex::new(());

    /// Move the working-set minimum (and the maximum with it) by `delta` bytes.
    fn resize(delta: isize) -> io::Result<()> {
        // SAFETY: plain Win32 calls on the current process; the out-pointers are locals.
        unsafe {
            let me = GetCurrentProcess();
            let (mut min, mut max) = (0usize, 0usize);
            if GetProcessWorkingSetSize(me, &mut min, &mut max) == 0 {
                return Err(io::Error::last_os_error());
            }
            let min2 = min.saturating_add_signed(delta);
            let max2 = max.saturating_add_signed(delta).max(min2);
            if SetProcessWorkingSetSize(me, min2, max2) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    pub(super) fn lock(start: usize, span: usize) -> io::Result<()> {
        let _g = RESIZE.lock().unwrap_or_else(|p| p.into_inner());
        // Locked pages count against the minimum working set: grow it by the span.
        resize(span as isize)?;
        // SAFETY: `start..start + span` is whole pages of a live allocation.
        if unsafe { VirtualLock(start as *const c_void, span) } == 0 {
            let e = io::Error::last_os_error();
            let _ = resize(-(span as isize));
            return Err(e);
        }
        Ok(())
    }

    pub(super) fn unlock(start: usize, span: usize) -> io::Result<()> {
        let _g = RESIZE.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: the span this guard locked, still inside its live allocation.
        if unsafe { VirtualUnlock(start as *const c_void, span) } == 0 {
            return Err(io::Error::last_os_error());
        }
        resize(-(span as isize))
    }

    /// The process's current working-set minimum (tests read the ratchet through it).
    #[cfg(test)]
    pub(super) fn working_set_min() -> usize {
        let (mut min, mut max) = (0usize, 0usize);
        // SAFETY: plain Win32 call on the current process; the out-pointers are locals.
        let ok = unsafe { GetProcessWorkingSetSize(GetCurrentProcess(), &mut min, &mut max) };
        assert_ne!(ok, 0, "GetProcessWorkingSetSize: {}", io::Error::last_os_error());
        min
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};
    use std::io;

    extern "C" {
        fn mlock(addr: *const c_void, len: usize) -> c_int;
        fn munlock(addr: *const c_void, len: usize) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub(super) fn page_size() -> usize {
        // SAFETY: no arguments, no state.
        (unsafe { getpagesize() }).max(1) as usize
    }

    /// A libc page-lock call's return code: `0` is success, anything else the OS error.
    pub(super) fn rc_result(rc: c_int) -> io::Result<()> {
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub(super) fn lock(start: usize, span: usize) -> io::Result<()> {
        // SAFETY: `mlock` only pins pages; the span is whole pages of a live allocation.
        rc_result(unsafe { mlock(start as *const c_void, span) })
    }

    pub(super) fn unlock(start: usize, span: usize) -> io::Result<()> {
        // SAFETY: the span this guard locked.
        rc_result(unsafe { munlock(start as *const c_void, span) })
    }
}

#[cfg(not(any(windows, unix)))]
mod sys {
    use std::io;

    pub(super) fn page_size() -> usize {
        1 << 16
    }

    pub(super) fn lock(_start: usize, _span: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "page locking is not available on this target",
        ))
    }

    pub(super) fn unlock(_start: usize, _span: usize) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The locking tests share the process working set; run them one at a time so one
    /// test's lock never shows up in another's reading.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|p| p.into_inner())
    }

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
    fn only_whole_pages_inside_the_buffer_are_locked() {
        assert_eq!(inner_pages(4096, 4096, 4096), (4096, 4096));
        assert_eq!(inner_pages(4100, 8192, 4096), (8192, 4096));
        assert_eq!(inner_pages(4100, 100, 4096), (8192, 0));
        assert_eq!(inner_pages(0, 8191, 4096), (0, 4096));
    }

    #[test]
    fn an_empty_buffer_locks_nothing() {
        assert_eq!(lock_resident(&[]).unwrap().locked_len(), 0);
    }

    #[cfg(any(windows, unix))]
    #[test]
    fn a_lock_is_released_when_its_guard_drops() {
        let _s = serial();
        let page = sys::page_size();
        let buf = vec![7u8; 4 * page];
        match lock_resident(&buf[1..]) {
            Ok(g) => {
                let n = g.locked_len() as u64;
                assert!(n >= 2 * page as u64, "{n}");
                let before = mlock_report();
                drop(g);
                let after = mlock_report();
                assert!(after.released_bytes >= before.released_bytes + n, "{before:?} {after:?}");
            }
            // RLIMIT_MEMLOCK / quota refusals are the documented failure mode.
            Err(e) => assert!(e.raw_os_error().is_some(), "{e}"),
        }
        assert!(buf.iter().all(|&b| b == 7), "locking must not touch the bytes");
    }

    #[cfg(windows)]
    #[test]
    fn regression_reloading_does_not_grow_the_working_set_minimum() {
        // A model reloaded many times must not ratchet the minimum (the old lock never
        // gave its growth back, until every lock was refused).
        let _s = serial();
        let page = sys::page_size();
        let buf = vec![1u8; 64 * page];
        let start = sys::working_set_min();
        let first = lock_resident(&buf).expect("lock");
        assert!(sys::working_set_min() >= start + first.locked_len(), "the lock grows the minimum");
        drop(first);
        for _ in 0..256 {
            drop(lock_resident(&buf).expect("a relock after an unlock is not refused"));
        }
        assert_eq!(sys::working_set_min(), start, "every unlock gives its growth back");
    }

    #[test]
    fn set_mlock_overrides_the_request_and_off_locks_nothing() {
        let _s = serial();
        set_mlock(false);
        assert!(!mlock_requested());
        let before = mlock_report();
        assert!(lock_if_requested(&[1, 2, 3]).is_none());
        assert_eq!(mlock_report().failed_bytes, before.failed_bytes);
        set_mlock(true);
        assert!(mlock_requested());
        let buf = vec![0u8; 2 * 65536];
        let g = lock_if_requested(&buf);
        let after = mlock_report();
        assert!(g.is_some() || after.failed_bytes >= before.failed_bytes + buf.len() as u64);
        set_mlock(false);
    }

    #[cfg(unix)]
    #[test]
    fn regression_unix_lock_and_unlock_share_one_return_code_check() {
        assert!(sys::rc_result(0).is_ok());
        assert!(sys::rc_result(-1).is_err());
    }
}
