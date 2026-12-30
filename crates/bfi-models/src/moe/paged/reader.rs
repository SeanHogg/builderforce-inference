//! The threads that read experts from the file and place them on the backend, and the lock they
//! share with the callers that wait. Nobody reads or places with that lock held.

mod buffers;
mod refusal;

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context};
use bfi_core::{panic_message, with_sequential, Backend, DType, Tensor};
use bfi_gguf::TensorReader;

use self::buffers::{Buffers, IdleBuffers, Memory};
use self::refusal::Freed;
use super::cache::{Arriving, Cache, Held, Key};
use crate::moe::paged_sizes::ReaderBuffers;
use crate::moe::paged_stats::ExpertStats;
use crate::moe::store::Expert;
use crate::weights::place_matrix_in;

/// How soon a caller that found no room looks again: a dropped handle wakes nobody.
const LOOK_AGAIN: Duration = Duration::from_millis(1);

/// One projection of the experts of a layer.
pub(super) struct Projection {
    pub(super) name: String,
    pub(super) ggml_type: u32,
    /// What it is placed as.
    pub(super) dtype: DType,
    /// Of one expert's matrix, as a file's header has them.
    pub(super) dims: [u64; 2],
    /// Of one expert, in the file.
    pub(super) bytes: u64,
}

impl Projection {
    /// Take one of `weights` out whose memory is just what an expert's takes: of its type and dims.
    fn take_fitting(&self, weights: &mut Vec<Tensor>) -> Option<Tensor> {
        let fits = |w: &Tensor| w.dtype == self.dtype && w.shape.iter().rev().map(|&d| d as u64).eq(self.dims);
        weights.iter().rposition(fits).map(|at| weights.swap_remove(at))
    }
}

pub(super) struct Layer {
    /// Gate, up and down.
    pub(super) projections: [Projection; 3],
    /// The most one expert takes once placed.
    pub(super) placed: u64,
}

/// What callers and readers have in common.
pub(super) struct Shared {
    /// `None` for a dense layer.
    pub(super) layers: Vec<Option<Layer>>,
    pub(super) backend: Arc<dyn Backend>,
    pub(super) stats: Arc<ExpertStats>,
    /// Bytes of the budget for experts.
    pub(super) cache_bytes: u64,
    /// And those set aside for what the readers read and convert into.
    pub(super) buffers: u64,
    /// Those of one job.
    pub(super) buffer_sizes: ReaderBuffers,
    pub(super) state: Mutex<State>,
    /// There is a job, or no reader is needed any more.
    pub(super) work: Condvar,
    /// An expert came, or failed to.
    pub(super) arrived: Condvar,
    /// How often a caller found no room, for a test that needs one to wait.
    #[cfg(test)]
    pub(super) refused: std::sync::atomic::AtomicU64,
}

/// One projection of one expert to read.
struct Job {
    key: Key,
    part: usize,
    ordered: Instant,
    /// A weight of an expert that went for this one, whose memory this one takes. The cache counts
    /// that memory as this expert's already.
    spare: Option<Tensor>,
}

pub(super) struct State {
    cache: Cache,
    /// Those nobody reads yet.
    jobs: VecDeque<Job>,
    closed: bool,
    /// Readers at a job. One that waits for memory is not.
    reading: usize,
    /// Callers between dropping experts and [`Shared::order`]'s end, where the weights that fit
    /// nowhere are free.
    freeing: usize,
    idle_buffers: IdleBuffers,
    freed: Freed,
}

impl State {
    pub(super) fn new(cache: Cache) -> Self {
        let (jobs, idle_buffers, freed) = (VecDeque::new(), IdleBuffers::default(), Freed::default());
        Self { cache, jobs, closed: false, reading: 0, freeing: 0, idle_buffers, freed }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes experts may take now ([`ExpertStats::give_up`]).
    pub(super) fn cache_bytes_now(&self) -> u64 {
        self.cache_bytes - self.stats.given_up()
    }

    /// Order the reads of those of `experts` that are not in memory, all at once, when there is
    /// room for them. Each expert takes at most `bytes`, and `cache_bytes` has room for all. With the
    /// handles comes when there was room, which is before any reader starts on them.
    pub(super) fn ask(&self, layer: usize, experts: &[u32], bytes: u64) -> (Vec<Held>, Instant) {
        let together = bytes.saturating_mul(experts.len() as u64);
        let mut state = self.lock();
        loop {
            // Memory given up after the caller saw what there was is not taken from this call,
            // or it would wait forever.
            state.cache.set_budget(self.cache_bytes_now().max(together));
            if let Some((held, missing)) = state.cache.admit(layer, experts, bytes) {
                let ordered = Instant::now();
                self.stats.count_asked(held.len(), held.len() - missing.len());
                self.show_held(&state);
                let (evicted, leaving) = (state.cache.take_evicted(), state.cache.take_leaving());
                state.freeing += usize::from(!evicted.is_empty());
                drop(state);
                self.order(missing, ordered, evicted, leaving);
                return (held, ordered);
            }
            #[cfg(test)]
            self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            state = self.arrived.wait_timeout(state, LOOK_AGAIN).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Tell the counters what experts and buffers take.
    fn show_held(&self, state: &State) {
        self.stats.set_held(self.buffers + state.cache.taken());
    }

    /// Queue the reads of `missing`, `ordered` then, each with one of the `evicted` weights that went
    /// for them where one fits. The others are freed here, without the lock, which with layers of
    /// different types is every token. Nothing is taken for `missing` before that, and `leaving`,
    /// what the evicted take beyond it, is counted until then: so the experts never take more than
    /// the cache counts.
    fn order(&self, missing: Vec<Key>, ordered: Instant, mut evicted: Vec<Tensor>, leaving: u64) {
        if missing.is_empty() && evicted.is_empty() {
            return;
        }
        let dropped = !evicted.is_empty();
        let mut jobs = Vec::with_capacity(3 * missing.len());
        for key in missing {
            for (part, projection) in self.layers[key.0].iter().flat_map(|layer| layer.projections.iter().enumerate()) {
                jobs.push(Job { key, part, ordered, spare: projection.take_fitting(&mut evicted) });
            }
        }
        drop(evicted);
        let mut state = self.lock();
        if dropped {
            state.freeing -= 1;
            // Also when every weight found a job: a refused reader may wait for just this.
            state.freed.given_back += 1;
            state.cache.freed(leaving);
            self.show_held(&state);
        }
        state.jobs.extend(jobs);
        drop(state);
        self.work.notify_all();
        if leaving > 0 {
            // There is room for a caller that waits for some.
            self.arrived.notify_all();
        }
    }

    /// The expert, once it is placed, or why it is not. A caller that has to wait has done so
    /// `since` then: that is counted, and an expert that is there already costs nobody anything.
    pub(super) fn wait_for(&self, held: Held, since: Instant) -> anyhow::Result<Arc<Expert>> {
        let arriving: Arc<Arriving> = match held {
            Held::Ready(expert) => return Ok(expert),
            Held::Arriving(arriving) => arriving,
        };
        if let Some(done) = arriving.get() {
            return done.clone().map_err(anyhow::Error::msg);
        }
        // An expert arrives with the lock held, so none comes between a look and the wait.
        let mut state = self.lock();
        let done = loop {
            if let Some(done) = arriving.get() {
                break done.clone();
            }
            state = self.arrived.wait(state).unwrap_or_else(PoisonError::into_inner);
        };
        drop(state);
        self.stats.clocks().waited(since.elapsed());
        done.map_err(anyhow::Error::msg)
    }

    /// Let every reader end.
    pub(super) fn close(&self) {
        self.lock().closed = true;
        self.work.notify_all();
    }

    /// The next projection to read, and buffers for it; `None` when the readers are to end.
    fn next_job(&self) -> Option<(Job, Buffers)> {
        let mut state = self.lock();
        while !state.closed {
            if let Some(job) = state.jobs.pop_front() {
                state.reading += 1;
                return Some((job, state.idle_buffers.take()));
            }
            state = self.work.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        None
    }

    /// One reader's life, with `file` its own.
    pub(super) fn read_until_closed(&self, mut file: TensorReader) {
        while let Some((mut job, mut buffers)) = self.next_job() {
            self.stats.clocks().taken(job.ordered.elapsed());
            let Job { key, part, .. } = job;
            // A caller waits for every part, so a panic must be an answer too.
            let got = catch_unwind(AssertUnwindSafe(|| self.read_making_room(&mut file, &mut buffers, &mut job)));
            let got = got.unwrap_or_else(|panic| Err(anyhow!("blk.{}, expert {}: {}", key.0, key.1, panic_message(panic.as_ref()))));
            // The spare weight of a read that failed goes before the cache stops counting it.
            drop(job);
            let mut state = self.lock();
            state.reading -= 1;
            state.freed.given_back += 1;
            state.idle_buffers.put(buffers);
            let last = state.cache.put(key, part, got);
            self.show_held(&state);
            drop(state);
            if last {
                self.arrived.notify_all();
            }
        }
    }

    /// The projection of an expert that `job` is for, from `file` onto the backend, by way of
    /// `buffers` and in the memory of its spare weight.
    fn read(&self, file: &mut TensorReader, buffers: &mut Buffers, job: &mut Job) -> anyhow::Result<Tensor> {
        let (layer, expert) = job.key;
        let layer = self.layers[layer].as_ref().context("a dense layer has no experts")?;
        let Projection { name, ggml_type, dims, bytes, .. } = &layer.projections[job.part];
        let memory = buffers.memory(self.buffer_sizes).with_context(|| format!("{name}, expert {expert}"))?;
        let Memory { read: into, converted } = memory;
        let start = u64::from(expert) * bytes;
        let clocks = self.stats.clocks();
        let read = clocks.reading(|| file.read(name, start..start + bytes, into));
        // Asked after the read, and before its error: another file written in this one's place
        // has other bytes here, or none.
        file.check_unchanged(name)?;
        let read = read?;
        self.stats.count_read(*bytes);
        let spare = job.spare.take();
        // The compute threads are not this one's to use.
        let place = || with_sequential(|| place_matrix_in(self.backend.as_ref(), name, *ggml_type, *dims, read, spare, converted));
        let placed = clocks.placing(place);
        placed.with_context(|| format!("{name}, expert {expert}"))
    }
}
