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

/// `out[i] = f(i, &mut out[i])` over every element.
pub fn for_each_indexed<T: Send>(out: &mut [T], f: impl Fn(usize, &mut T) + Sync + Send) {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() {
        out.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
        return;
    }
    out.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
}

/// `f(chunk_index, chunk)` over `chunk`-sized slices of `out`.
pub fn for_each_chunk_indexed<T: Send>(
    out: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() {
        out.par_chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
        return;
    }
    out.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
}

/// Which threads run a [`for_each_task`] region. Decode regions use the spinning team,
/// multi-token (prefill) regions use rayon, so the two thread sets never both spin for
/// work inside one forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// The spinning decode team (`crate::team`), natively; rayon elsewhere.
    Team,
    Rayon,
}

impl Pool {
    /// The pool for a region over `n_tokens` tokens: the team for one (decode).
    pub fn for_tokens(n_tokens: usize) -> Self {
        if n_tokens == 1 {
            Pool::Team
        } else {
            Pool::Rayon
        }
    }
}

/// Tasks per thread a region is split into (load balance on a busy machine).
pub const TASKS_PER_THREAD: usize = 4;

/// Items per task when `n` items are split into [`TASKS_PER_THREAD`] tasks per thread,
/// at least `min` (a task's fixed cost against its work) and at least 1.
pub fn task_len(n: usize, min: usize) -> usize {
    n.div_ceil(current_threads() * TASKS_PER_THREAD).max(min).max(1)
}

/// `f(task)` for every task, each task its own unit of work (no further splitting), on
/// `pool`. Team tasks must not call rayon (see `crate::team`).
#[cfg_attr(target_arch = "wasm32", allow(unused_variables, unused_mut))]
pub fn for_each_task<T: Send>(pool: Pool, mut tasks: Vec<T>, f: impl Fn(T) + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    if parallel() && tasks.len() > 1 && pool == Pool::Team {
        let slots = TaskSlots(tasks.into_iter().map(|t| std::cell::UnsafeCell::new(Some(t))).collect());
        if crate::team::run(slots.0.len(), &|i| f(slots.take(i).expect("each task runs once"))) {
            return;
        }
        tasks = slots.0.into_iter().filter_map(|c| c.into_inner()).collect();
    }
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() && tasks.len() > 1 {
        tasks.into_par_iter().with_max_len(1).for_each(f);
        return;
    }
    tasks.into_iter().for_each(f);
}

/// [`for_each_task`]'s tasks, each taken by exactly one team task.
#[cfg(not(target_arch = "wasm32"))]
struct TaskSlots<T>(Vec<std::cell::UnsafeCell<Option<T>>>);

// SAFETY: slot `i` is only touched by the single team task `i` (or, when the team
// refused the region, after `run` returned), so no slot is shared between threads.
#[cfg(not(target_arch = "wasm32"))]
unsafe impl<T: Send> Sync for TaskSlots<T> {}

#[cfg(not(target_arch = "wasm32"))]
impl<T> TaskSlots<T> {
    fn take(&self, i: usize) -> Option<T> {
        // SAFETY: the team runs each index exactly once, so slot `i` has one user.
        unsafe { (*self.0[i].get()).take() }
    }
}

/// Fewest elements [`map`] / [`zip_map`] split across threads: below it a fork-join
/// costs more than the elementwise work it shares (a decode step's vectors).
#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
pub(crate) const MIN_PAR_ELEMS: usize = 1 << 15;

/// `xs.map(f).collect()`.
pub fn map<T: Sync, U: Send>(xs: &[T], f: impl Fn(&T) -> U + Sync + Send) -> Vec<U> {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() && xs.len() >= MIN_PAR_ELEMS {
        return xs.par_iter().map(f).collect();
    }
    xs.iter().map(f).collect()
}

/// `zip(a, b).map(f).collect()`.
pub fn zip_map<A: Sync, B: Sync, U: Send>(
    a: &[A],
    b: &[B],
    f: impl Fn(&A, &B) -> U + Sync + Send,
) -> Vec<U> {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    if parallel() && a.len() >= MIN_PAR_ELEMS {
        return a.par_iter().zip(b.par_iter()).map(|(x, y)| f(x, y)).collect();
    }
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
    use std::sync::OnceLock;
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        let physical = sysinfo::System::physical_core_count();
        let bfi = std::env::var("BFI_THREADS").ok();
        let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
        let want = choose_threads(bfi.as_deref(), rayon_env.as_deref(), physical, logical);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_match_sequential() {
        let mut v = vec![0usize; 10];
        for_each_indexed(&mut v, |i, x| *x = i * 2);
        assert_eq!(v, (0..10).map(|i| i * 2).collect::<Vec<_>>());

        let mut c = vec![0usize; 6];
        for_each_chunk_indexed(&mut c, 2, |i, ch| ch.fill(i));
        assert_eq!(c, vec![0, 0, 1, 1, 2, 2]);

        assert_eq!(map(&[1, 2, 3], |x| x + 1), vec![2, 3, 4]);
        assert_eq!(zip_map(&[1, 2], &[10, 20], |a, b| a + b), vec![11, 22]);
    }

    #[test]
    fn thread_count_prefers_env_then_physical_then_logical() {
        assert_eq!(choose_threads(Some("6"), None, Some(8), 16), 6);
        assert_eq!(choose_threads(Some(" 3 "), None, None, 16), 3);
        assert_eq!(choose_threads(Some("0"), None, Some(8), 16), 8, "0 is not a count");
        assert_eq!(choose_threads(Some("lots"), None, Some(8), 16), 8, "garbage falls through");
        assert_eq!(choose_threads(None, None, Some(8), 16), 8);
        assert_eq!(choose_threads(None, None, None, 16), 16);
        assert_eq!(choose_threads(None, None, Some(0), 12), 12);
        assert_eq!(choose_threads(None, None, None, 0), 1);
        assert_eq!(choose_threads(Some("32"), None, Some(8), 16), 32, "an explicit request may oversubscribe");
    }

    #[test]
    fn rayon_num_threads_is_the_fallback_after_bfi_threads() {
        assert_eq!(choose_threads(None, Some("5"), Some(8), 16), 5);
        assert_eq!(choose_threads(Some("3"), Some("5"), Some(8), 16), 3, "BFI_THREADS wins");
        assert_eq!(choose_threads(Some("x"), Some("5"), Some(8), 16), 5, "invalid BFI_THREADS falls to RAYON_NUM_THREADS");
        assert_eq!(choose_threads(None, Some("0"), Some(8), 16), 8);
    }

    #[test]
    fn physical_is_clamped_to_logical_and_requests_to_4x_logical() {
        // `sysinfo` reports host cores; a cgroup / affinity limit shows only in `logical`.
        assert_eq!(choose_threads(None, None, Some(64), 2), 2);
        assert_eq!(choose_threads(Some("1000"), None, Some(8), 16), MAX_OVERSUBSCRIBE * 16);
        assert_eq!(choose_threads(None, Some("1000"), None, 2), MAX_OVERSUBSCRIBE * 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn init_global_pool_is_idempotent_and_matches_rayon() {
        let n = init_global_pool();
        assert!(n >= 1);
        assert_eq!(init_global_pool(), n);
        assert_eq!(rayon::current_num_threads(), n);
    }

    #[test]
    fn with_sequential_turns_parallelism_off_and_restores_it() {
        assert_eq!(parallel(), cfg!(any(not(target_arch = "wasm32"), target_feature = "atomics")));
        with_sequential(|| {
            assert!(!parallel());
            with_sequential(|| assert!(!parallel()));
            assert!(!parallel());
        });
        assert_eq!(parallel(), cfg!(any(not(target_arch = "wasm32"), target_feature = "atomics")));
    }
}
