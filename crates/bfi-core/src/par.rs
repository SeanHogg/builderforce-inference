//! Data-parallel helpers: `rayon` natively and in the threaded browser build, plain
//! loops in the default wasm32 build.
//!
//! The browser has threads only on a cross-origin-isolated page with a worker pool:
//! `bfi-web`'s threaded artifact (`+atomics`, `wasm-bindgen-rayon`) runs these on rayon;
//! the default artifact runs them sequentially. Every CPU kernel goes through these
//! shapes so the split lives here, once. Each element / chunk is computed by the same
//! code on any thread, so results are bit-identical whatever the thread count.
//!
//! [`with_sequential`] runs a closure with parallelism off on the calling thread — the
//! single-thread reference the threaded build's self-check compares against.

use std::cell::Cell;

#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
use rayon::prelude::*;

mod step;
pub use step::{for_each_part_step, for_each_row_step, in_step, zip_map_step};

thread_local! {
    static SEQUENTIAL: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` with every helper below sequential on this thread (nested calls included).
pub fn with_sequential<R>(f: impl FnOnce() -> R) -> R {
    let before = SEQUENTIAL.with(|s| s.replace(true));
    let out = f();
    SEQUENTIAL.with(|s| s.set(before));
    out
}

/// Parallel here: threads exist in this build and [`with_sequential`] is not active.
#[inline]
#[cfg_attr(all(target_arch = "wasm32", not(target_feature = "atomics")), allow(dead_code))]
fn parallel() -> bool {
    cfg!(any(not(target_arch = "wasm32"), target_feature = "atomics")) && !SEQUENTIAL.with(|s| s.get())
}

/// Threads a region started here is split over: 1 under [`with_sequential`].
pub(crate) fn region_threads() -> usize {
    if parallel() { current_threads() } else { 1 }
}

/// Threads the helpers below spread work over (1 in the default wasm32 build).
pub fn current_threads() -> usize {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    {
        rayon::current_num_threads()
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    {
        1
    }
}

/// `f(chunk_index, chunk)` over `chunk`-sized slices of `out`, on `pool`: a
/// decode-sized step's chunks go to the team in [`for_each_task`] runs of
/// [`task_len`] chunks, a prefill's to rayon. Each chunk is computed by the same `f`
/// either way, so the bits do not depend on the pool. As in [`for_each_task`], a call
/// made while the team is busy (another caller's region, or nested inside a team task)
/// falls back to rayon. Team tasks must not call rayon (`crate::team`), so a team task
/// must not call this with a team pool.
pub fn for_each_chunk_indexed<T: Send>(
    pool: Pool,
    out: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let chunk = chunk.max(1);
    if pool.is_team() {
        let per_task = task_len(out.len().div_ceil(chunk), 1);
        let tasks: Vec<_> = out.chunks_mut(chunk * per_task).enumerate().collect();
        for_each_task(pool, tasks, |(i, run)| {
            for (j, c) in run.chunks_mut(chunk).enumerate() {
                f(i * per_task + j, c);
            }
        });
        return;
    }
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() {
        out.par_chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
        return;
    }
    out.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
}

/// [`for_each_chunk_indexed`] outside any forward step (placing weights at load), so on rayon
/// and never on the spinning team.
pub fn for_each_chunk_at_load<T: Send>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    for_each_chunk_indexed(Pool { team: false }, out, chunk, f);
}

/// Most tokens a forward step may cover and still be decode-sized: a decode, a
/// spec-decode verify batch, a small chunk. Its regions are short and many, so a rayon
/// wake-up per region costs more than the work.
pub const DECODE_MAX_TOKENS: usize = 16;

/// Whether a region over `n_tokens` tokens is decode-sized ([`DECODE_MAX_TOKENS`]).
/// THE one predicate every [`Pool`] comes from, so the matmuls and the attention of
/// one forward step always pick the same pool.
pub fn decode_sized(n_tokens: usize) -> bool {
    n_tokens <= DECODE_MAX_TOKENS
}

/// Which threads run a [`for_each_task`] region: the spinning team for a decode-sized
/// step, rayon for a longer (prefill) one, so the two thread sets never both spin for
/// work inside one forward. Built only by [`Pool::for_tokens`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    team: bool,
}

impl Pool {
    /// The pool for a region of a forward step over `n_tokens` tokens ([`decode_sized`]), or
    /// for one over `n_tokens` rows of the longer step that [`in_step`] runs.
    pub fn for_tokens(n_tokens: usize) -> Self {
        let pool = Pool { team: decode_sized(step::step_tokens(n_tokens)) };
        #[cfg(test)]
        PICKED.with(|p| {
            let (team, rayon) = p.get();
            p.set((team + usize::from(pool.team), rayon + usize::from(!pool.team)));
        });
        pool
    }

    /// Whether this region runs on the spinning team (`crate::team`; rayon elsewhere).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn is_team(self) -> bool {
        self.team
    }
}

#[cfg(test)]
thread_local! {
    /// The pools picked on this thread: the team's and rayon's count.
    static PICKED: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// How often `f` picked the team and rayon on this thread.
#[cfg(test)]
pub(crate) fn pools_picked(f: impl FnOnce()) -> (usize, usize) {
    PICKED.with(|p| p.set((0, 0)));
    f();
    PICKED.with(Cell::get)
}

/// Tasks per thread a region is split into (load balance on a busy machine).
pub const TASKS_PER_THREAD: usize = 4;

/// Items per task when `n` items are split into [`TASKS_PER_THREAD`] tasks per thread,
/// at least `min` (a task's fixed cost against its work) and at least 1.
pub fn task_len(n: usize, min: usize) -> usize {
    task_len_for(n, min, current_threads())
}

/// [`task_len`] for `threads` threads.
pub fn task_len_for(n: usize, min: usize, threads: usize) -> usize {
    n.div_ceil(threads.max(1) * TASKS_PER_THREAD).max(min).max(1)
}

/// `f(task)` for every task, each task its own unit of work (no further splitting), on
/// `pool` ([`for_each_index`] over the tasks). Team tasks must not call rayon (see
/// `crate::team`).
pub fn for_each_task<T: Send>(pool: Pool, tasks: Vec<T>, f: impl Fn(T) + Sync + Send) {
    let slots = TaskSlots(tasks.into_iter().map(|t| std::cell::UnsafeCell::new(Some(t))).collect());
    for_each_index(pool, slots.0.len(), &|i| f(slots.take(i).expect("each task runs once")));
}

/// `f(i)` for every `i` in `0..n`, each index its own unit of work, on `pool`: the decode
/// team (`crate::team::run`) for a team pool, else — or when the team is busy (another
/// caller's region, or nested inside a team task) — rayon, else a plain loop. Each index
/// runs exactly once, so a caller that keeps its work list in a reused buffer and splits
/// it by index allocates nothing per region. Team tasks must not call rayon.
///
/// `false` when the region ran on rayon only because the team was busy: such a region's
/// time says nothing about the next one's (`cpu::decode_pick`).
#[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
pub fn for_each_index(pool: Pool, n: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    let team = parallel() && n > 1 && pool.is_team();
    #[cfg(not(target_arch = "wasm32"))]
    if team && crate::team::run(n, f) {
        return true;
    }
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() && n > 1 {
        (0..n).into_par_iter().with_max_len(1).for_each(f);
        #[cfg(not(target_arch = "wasm32"))]
        return !(team && crate::team::serves(n));
        #[cfg(target_arch = "wasm32")]
        return true;
    }
    (0..n).for_each(f);
    true
}

/// One [`for_each_task`] region of `n_tasks` empty tasks on the pool of an `n_tokens`-token
/// step (the team when [`decode_sized`], else rayon): what a backend op's parallel region
/// costs when it has no work. `decode_profile` times it on both pools.
pub fn empty_region(n_tokens: usize, n_tasks: usize) {
    for_each_task(Pool::for_tokens(n_tokens), (0..n_tasks).collect(), |i| {
        std::hint::black_box(i);
    });
}

/// [`for_each_task`]'s tasks, each taken by exactly one [`for_each_index`] index.
struct TaskSlots<T>(Vec<std::cell::UnsafeCell<Option<T>>>);

// SAFETY: slot `i` is only touched by the single index `i` of one `for_each_index`
// region, which runs each index exactly once, so no slot is shared between threads.
unsafe impl<T: Send> Sync for TaskSlots<T> {}

impl<T> TaskSlots<T> {
    fn take(&self, i: usize) -> Option<T> {
        // SAFETY: `for_each_index` runs each index exactly once, so slot `i` has one user.
        unsafe { (*self.0[i].get()).take() }
    }
}

/// Fewest elements [`map`] / [`zip_map`] split across threads: below it a fork-join
/// costs more than the elementwise work it shares (a decode step's vectors).
#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
pub(crate) const MIN_PAR_ELEMS: usize = 1 << 15;

/// `xs.map(f).collect()` on `pool` ([`zip_map`] with no second input).
pub fn map<T: Sync, U: Send + Copy + Default>(pool: Pool, xs: &[T], f: impl Fn(&T) -> U + Sync + Send) -> Vec<U> {
    zip_map(pool, xs, xs, |x, _| f(x))
}

/// `zip(a, b).map(f).collect()` on `pool`: split across threads only from
/// [`MIN_PAR_ELEMS`], in [`for_each_chunk_indexed`] chunks (the team for a
/// decode-sized step, rayon for a prefill). Elementwise, so the bits never depend on it.
pub fn zip_map<A: Sync, B: Sync, U: Send + Copy + Default>(
    pool: Pool,
    a: &[A],
    b: &[B],
    f: impl Fn(&A, &B) -> U + Sync + Send,
) -> Vec<U> {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() && a.len().min(b.len()) >= MIN_PAR_ELEMS {
        let n = a.len().min(b.len());
        let mut out = vec![U::default(); n];
        let chunk = task_len(n, MIN_PAR_ELEMS / 8);
        for_each_chunk_indexed(pool, &mut out, chunk, |c, part| {
            for (j, v) in part.iter_mut().enumerate() {
                *v = f(&a[c * chunk + j], &b[c * chunk + j]);
            }
        });
        return out;
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    let _ = pool;
    a.iter().zip(b.iter()).map(|(x, y)| f(x, y)).collect()
}

/// An explicit thread request above `MAX_OVERSUBSCRIBE ×` the logical CPUs is clamped.
pub const MAX_OVERSUBSCRIBE: usize = 4;

/// The thread count for the global pool, in order:
/// 1. a positive `BFI_THREADS` (`bfi_threads`),
/// 2. else a positive `RAYON_NUM_THREADS` (`rayon_threads`) — rayon's own knob, which an
///    explicit pool size would otherwise silently override,
/// 3. else the physical core count (GEMV is memory-bound; SMT siblings share a core's
///    load ports and caches), never above `logical`: `available_parallelism` honours
///    cgroup quotas and affinity masks, while `sysinfo` reports the host's cores,
/// 4. else `logical`.
///
/// An explicit request (1 or 2) is clamped to `MAX_OVERSUBSCRIBE × logical`.
pub fn choose_threads(
    bfi_threads: Option<&str>,
    rayon_threads: Option<&str>,
    physical: Option<usize>,
    logical: usize,
) -> usize {
    let logical = logical.max(1);
    let parse = |s: Option<&str>| s.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0);
    if let Some(n) = parse(bfi_threads).or_else(|| parse(rayon_threads)) {
        return n.min(MAX_OVERSUBSCRIBE * logical);
    }
    physical.filter(|&p| p > 0).map_or(logical, |p| p.min(logical))
}

/// Size rayon's global pool once per process ([`choose_threads`]) and return the
/// count the pool runs. Idempotent; when a global pool already exists (someone built
/// it first) it is kept and its count returned — never a panic. The `bfi` CLI and the
/// `bfi-node` engine call this before any kernel runs.
#[cfg(not(target_arch = "wasm32"))]
pub fn init_global_pool() -> usize {
    init_global_pool_with_hint(None)
}

/// Like [`init_global_pool`], but a measured count can lower the automatic default.
/// Both thread environment variables retain precedence, including their usual limits.
#[cfg(not(target_arch = "wasm32"))]
pub fn init_global_pool_with_hint(hint: Option<usize>) -> usize {
    use std::sync::OnceLock;
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        let physical = sysinfo::System::physical_core_count();
        let bfi = std::env::var("BFI_THREADS").ok();
        let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
        let default = choose_threads(None, None, physical, logical);
        let automatic = hint.filter(|&n| n > 0 && n < default).unwrap_or(default);
        let want = choose_threads(bfi.as_deref(), rayon_env.as_deref(), Some(automatic), logical);
        let asked = bfi.or(rayon_env).and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0);
        if asked > want {
            eprintln!("bfi: {asked} threads requested; clamped to {want} ({MAX_OVERSUBSCRIBE}x the {logical} logical CPUs)");
        }
        match rayon::ThreadPoolBuilder::new().num_threads(want).build_global() {
            Ok(()) => want,
            Err(e) => {
                let have = rayon::current_num_threads();
                eprintln!("bfi: keeping the existing {have}-thread pool (wanted {want}): {e}");
                have
            }
        }
    })
}

/// The browser sizes its own pool (`bfi-web`'s `initThreadPool`); this only reports it.
#[cfg(target_arch = "wasm32")]
pub fn init_global_pool() -> usize {
    current_threads()
}

/// `f` on a `threads`-thread pool (natively), so a split really happens even when the test
/// runner has one thread.
#[cfg(test)]
pub(crate) fn on_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    return rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        f()
    }
}

#[cfg(test)]
#[path = "par_tests.rs"]
mod tests;
