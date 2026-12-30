//! An allocator that counts what a test process holds, and can have an end.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The system's allocator, the bytes it has given out, now and the most so far, and the most it
/// gives out.
struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Fewer bytes than this are never refused: what a test does not ask about cannot fail.
const LARGE: usize = 64 << 10;
/// How often that many or more were asked for.
static LARGE_ASKED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every answer is the system allocator's own, or null, which is a refusal; `alloc_zeroed`
// and `realloc` are the trait's, over these two.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Relaxed) + layout.size();
        LARGE_ASKED.fetch_add(usize::from(layout.size() >= LARGE), Relaxed);
        if layout.size() >= LARGE && held > MOST.load(Relaxed) {
            HELD.fetch_sub(layout.size(), Relaxed);
            return std::ptr::null_mut();
        }
        PEAK.fetch_max(held, Relaxed);
        // SAFETY: the caller's layout, passed on.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// No other test builds, runs or drops anything while this is held: the counts are the process's.
/// A test takes it first, so that it is dropped last.
pub struct Alone(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Alone {
    pub fn wait() -> Self {
        static ONE: Mutex<()> = Mutex::new(());
        // A test that failed left nothing behind that the next one reads.
        Self(ONE.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// What `run` gives, and the bytes it took at its fullest beside those held before.
    pub fn peak<T>(&self, run: impl FnOnce() -> T) -> (T, usize) {
        let before = self.held();
        PEAK.store(before, Relaxed);
        let got = run();
        (got, PEAK.load(Relaxed) - before)
    }

    /// What `run` gives, and how often it asked for a buffer of [`LARGE`] bytes or more.
    pub fn large<T>(&self, run: impl FnOnce() -> T) -> (T, usize) {
        let before = LARGE_ASKED.load(Relaxed);
        let got = run();
        (got, LARGE_ASKED.load(Relaxed) - before)
    }

    /// The bytes held now.
    pub fn held(&self) -> usize {
        HELD.load(Relaxed)
    }

    /// `run` on a machine that has `more` bytes beside those held now.
    pub fn with_only<T>(&self, more: usize, run: impl FnOnce() -> T) -> T {
        /// Ends it when `run` panics too.
        struct Until;
        impl Drop for Until {
            fn drop(&mut self) {
                MOST.store(usize::MAX, Relaxed);
            }
        }
        let _until = Until;
        MOST.store(self.held() + more, Relaxed);
        run()
    }
}
