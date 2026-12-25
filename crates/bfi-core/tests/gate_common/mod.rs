// Branch-only: allocations (whole process, CubeCL's device thread included) and time of a
// decode-shaped load: `tokens` steps of 592 launches (28 qwen3 layers) and one readback.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use bfi_core::resident::{block_on, open_native, Gpu};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static A: Counting = Counting;

pub fn run(label: &str, work: impl Fn(&Gpu, &dyn Fn())) {
    let g = open_native().expect("a device");
    let a = g.upload_f32(&[0.0; 256]);
    let b = g.upload_f32(&[1.0; 256]);
    for tokens in [0usize, 1, 8, 64] {
        // `0` is a warm-up of the largest size.
        let steps = if tokens == 0 { 64 } else { tokens };
        let decode = || {
            for _ in 0..steps {
                for _ in 0..592 {
                    g.add_inplace(&a, &b);
                }
                block_on(g.read_f32(&a)).unwrap();
            }
        };
        let (mut us, mut allocs) = (Vec::new(), Vec::new());
        for _ in 0..15 {
            let (n, t) = (ALLOCS.load(Relaxed), Instant::now());
            work(&g, &decode);
            us.push(t.elapsed().as_micros() as f64 / steps as f64);
            allocs.push((ALLOCS.load(Relaxed) - n) / steps as u64);
        }
        us.sort_by(f64::total_cmp);
        allocs.sort();
        if tokens > 0 {
            println!(
                "COST {label} tokens={tokens} us/token p50={:.0} min={:.0} max={:.0} allocs/token p50={}",
                us[7], us[0], us[14], allocs[7]
            );
        }
    }
}
