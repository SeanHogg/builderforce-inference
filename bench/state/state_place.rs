//! Branch-only: `state_place <gguf> <reps> <lens> <shift>`: one decode step at fixed lengths, with every KV buffer
//! at a chosen offset in its page. `shift` rotates the order of the placements.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

use bfi_core::{Storage, Tensor};

const PAGE: usize = 4096;
/// Blocks from this size on are placed; smaller ones go to malloc unchanged.
const LARGE: usize = 1 << 20;
/// The page offset of the next large blocks. `STAGGER` gives each block another one.
static OFFSET: AtomicUsize = AtomicUsize::new(16);
static BLOCK: AtomicUsize = AtomicUsize::new(0);
const STAGGER: usize = usize::MAX;

struct Placed;

fn large(l: &Layout) -> bool {
    l.size() >= LARGE && l.align() <= 16
}

fn padded(l: &Layout) -> Layout {
    Layout::from_size_align(l.size() + 2 * PAGE, 16).unwrap()
}

/// The first address after a 16-byte header at the wanted page offset; the header keeps `base`.
unsafe fn place(base: *mut u8) -> *mut u8 {
    if base.is_null() {
        return base;
    }
    let want = match OFFSET.load(Relaxed) {
        STAGGER => (BLOCK.fetch_add(1, Relaxed) * 576 + 64) % PAGE,
        o => o,
    };
    let from = base as usize + 16;
    let at = from + (want + PAGE - from % PAGE) % PAGE;
    let at = base.add(at - base as usize);
    (at.sub(16) as *mut *mut u8).write(base);
    at
}

unsafe impl GlobalAlloc for Placed {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if large(&l) { place(System.alloc(padded(&l))) } else { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if large(&l) { place(System.alloc_zeroed(padded(&l))) } else { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if large(&l) { System.dealloc((p.sub(16) as *mut *mut u8).read(), padded(&l)) } else { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Placed = Placed;

fn at(t: &Tensor) -> usize {
    match &t.storage {
        Storage::F32(v) => v.as_ptr() as usize,
        Storage::Quant { bytes, .. } => bytes.as_ptr() as usize,
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args[2].parse()?;
    let lens: Vec<usize> = args[3].split(',').map(|s| s.parse().unwrap()).collect();
    let mut places = vec![16, 48, 64, 1088, 2112, 3136, STAGGER];
    let shift = args[4].parse::<usize>()? % places.len();
    places.rotate_left(shift);
    bfi_core::init_global_pool();
    let model = bfi_models::load_model(&bfi_gguf::GgufFile::open(&args[1])?, Arc::new(bfi_core::CpuBackend))?;
    let mut layout = model.state_layout();
    layout.n_ctx = layout.n_ctx.min(4096);
    for (order, &place) in places.iter().enumerate() {
        BLOCK.store(0, Relaxed);
        OFFSET.store(place, Relaxed);
        let mut state = bfi_models::SeqState::allocate(&layout);
        OFFSET.store(16, Relaxed);
        let offsets: Vec<String> = (0..3).flat_map(|l| [at(&state.k[l]) % PAGE, at(&state.v[l]) % PAGE]).map(|o| o.to_string()).collect();
        let name = if place == STAGGER { "stagger".into() } else { place.to_string() };
        for &n in &lens {
            let mut ns = Vec::new();
            for rep in 0..reps + reps / 5 {
                state.n = n;
                let t = Instant::now();
                std::hint::black_box(model.forward(&[1], &[n as i32], &mut state)?);
                if rep >= reps / 5 {
                    ns.push(t.elapsed().as_nanos() as u64);
                }
            }
            ns.sort();
            println!("SC {name}|{order}|{n}|{}|{}|kv%4096={}", ns[reps / 2], ns[reps / 20], offsets.join(","));
        }
    }
    Ok(())
}
