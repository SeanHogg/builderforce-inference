// Branch-only: allocations and time of one sequence-state operation.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static A: Counting = Counting;

pub fn cost<T>(what: &str, size: usize, reps: usize, mut setup: impl FnMut() -> T, mut work: impl FnMut(T)) {
    let (mut ns, mut allocs, mut bytes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..reps + reps / 5 {
        let x = setup();
        let (a, b, t) = (ALLOCS.load(Relaxed), BYTES.load(Relaxed), Instant::now());
        work(x);
        ns.push(t.elapsed().as_nanos() as u64);
        allocs.push(ALLOCS.load(Relaxed) - a);
        bytes.push(BYTES.load(Relaxed) - b);
    }
    for v in [&mut ns, &mut allocs, &mut bytes] {
        v.drain(..reps / 5); // warm-up
        v.sort();
    }
    println!("STATECOST {what}|{size}|{}|{}|{}|{}", ns[reps / 2], ns[0], allocs[reps / 2], bytes[reps / 2]);
}
