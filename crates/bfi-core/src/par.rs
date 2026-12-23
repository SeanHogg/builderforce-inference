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
    /// The pool for a region of a forward step over `n_tokens` tokens ([`decode_sized`]).
    pub fn for_tokens(n_tokens: usize) -> Self {
        Pool { team: decode_sized(n_tokens) }
    }

    /// Whether this region runs on the spinning team (`crate::team`; rayon elsewhere).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn is_team(self) -> bool {
        self.team
    }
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
/// `pool`. Team tasks must not call rayon (see `crate::team`).
#[cfg_attr(target_arch = "wasm32", allow(unused_variables, unused_mut))]
pub fn for_each_task<T: Send>(pool: Pool, mut tasks: Vec<T>, f: impl Fn(T) + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    if parallel() && tasks.len() > 1 && pool.is_team() {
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
    fn the_pool_is_the_decode_sized_predicate() {
        for n in 0..=4 * DECODE_MAX_TOKENS {
            assert_eq!(Pool::for_tokens(n).is_team(), decode_sized(n), "n={n}");
        }
        assert!(Pool::for_tokens(1).is_team());
        assert!(Pool::for_tokens(5).is_team(), "a spec-decode verify batch is decode-sized");
        assert!(!Pool::for_tokens(512).is_team());
        assert_eq!(task_len_for(1024, 1, 8), 32);
        assert_eq!(task_len_for(10, 16, 8), 16);
        assert_eq!(task_len_for(0, 0, 0), 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn regression_every_region_picks_its_pool_from_its_token_count() {
        // regression: matmuls of a 2..=8-token step ran on the team while that step's
        // attention ran on rayon (`n == 1` decided the pool), so both spun. Every
        // `for_each_task` call site must pass `Pool::for_tokens(<its token count>)`.
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut sites = 0;
        let mut stack = vec![src];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().is_none_or(|e| e != "rs") || path.ends_with("par.rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                for (at, _) in text.match_indices("par::for_each_task(") {
                    let args = &text[at + "par::for_each_task(".len()..];
                    assert!(args.starts_with("par::Pool::for_tokens("), "{}: a region not sized by its tokens", path.display());
                    sites += 1;
                }
            }
        }
        assert!(sites >= 3, "gemv, qmatmul and attention regions found: {sites}");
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
