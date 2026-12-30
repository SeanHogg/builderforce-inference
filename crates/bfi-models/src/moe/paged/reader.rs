//! The threads that read experts from the file and place them on the backend, and the lock they
//! share with the callers that wait. Nobody reads or places with that lock held.

mod refusal;

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context};
use bfi_core::{panic_message, with_sequential, zeroed_vec, Backend, Tensor};
use bfi_gguf::GgufFile;

use self::refusal::Freed;
use super::cache::{Arriving, Cache, Held, Key};
use crate::moe::paged_stats::ExpertStats;
use crate::moe::store::Expert;
use crate::weights::Tables;

/// How soon a caller that found no room looks again: a dropped handle wakes nobody.
const LOOK_AGAIN: Duration = Duration::from_millis(1);

/// One projection of the experts of a layer.
pub(super) struct Projection {
    pub(super) name: String,
    pub(super) ggml_type: u32,
    /// Of one expert's matrix, as a file's header has them.
    pub(super) dims: [u64; 2],
    /// Of one expert, in the file.
    pub(super) bytes: u64,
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
    pub(super) tables: Tables,
    pub(super) stats: Arc<ExpertStats>,
    /// Bytes of the budget for experts.
    pub(super) cache_bytes: u64,
    /// And those set aside for what the readers read into.
    pub(super) buffers: u64,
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
}

pub(super) struct State {
    cache: Cache,
    /// Those nobody reads yet.
    jobs: VecDeque<Job>,
    closed: bool,
    /// Readers at a job. One that waits for memory is not.
    reading: usize,
    freed: Freed,
}

impl State {
    pub(super) fn new(cache: Cache) -> Self {
        Self { cache, jobs: VecDeque::new(), closed: false, reading: 0, freed: Freed::default() }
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
    /// room for them. Each expert takes at most `bytes`, and `cache_bytes` has room for all.
    pub(super) fn ask(&self, layer: usize, experts: &[u32], bytes: u64) -> Vec<Held> {
        let together = bytes.saturating_mul(experts.len() as u64);
        let mut state = self.lock();
        loop {
            // Memory given up after the caller saw what there was is not taken from this call,
            // or it would wait forever.
            state.cache.set_budget(self.cache_bytes_now().max(together));
            if let Some((held, missing)) = state.cache.admit(layer, experts, bytes) {
                self.stats.count_asked(held.len(), held.len() - missing.len());
                self.stats.set_held(self.buffers + state.cache.used());
                let ordered = Instant::now();
                state.jobs.extend(missing.into_iter().flat_map(|key| (0..3).map(move |part| Job { key, part, ordered })));
                drop(state);
                self.work.notify_all();
                return held;
            }
            #[cfg(test)]
            self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            state = self.arrived.wait_timeout(state, LOOK_AGAIN).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// The expert, once it is placed, or why it is not.
    pub(super) fn wait_for(&self, held: Held) -> anyhow::Result<Arc<Expert>> {
        let arriving: Arc<Arriving> = match held {
            Held::Ready(expert) => return Ok(expert),
            Held::Arriving(arriving) => arriving,
        };
        let mut state = self.lock();
        loop {
            if let Some(done) = arriving.get() {
                return done.clone().map_err(anyhow::Error::msg);
            }
            state = self.arrived.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Let every reader end.
    pub(super) fn close(&self) {
        self.lock().closed = true;
        self.work.notify_all();
    }

    /// The next projection to read; `None` when the readers are to end.
    fn next_job(&self) -> Option<Job> {
        let mut state = self.lock();
        while !state.closed {
            if let Some(job) = state.jobs.pop_front() {
                state.reading += 1;
                return Some(job);
            }
            state = self.work.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        None
    }

    /// One reader's life. Its handles to `file` are its own.
    pub(super) fn read_until_closed(&self, file: &GgufFile) {
        while let Some(job) = self.next_job() {
            self.stats.clocks().taken(job.ordered.elapsed());
            let Job { key, part, .. } = job;
            // A caller waits for every part, so a panic must be an answer too.
            let got = catch_unwind(AssertUnwindSafe(|| self.read_making_room(file, &job)));
            let got = got.unwrap_or_else(|panic| Err(anyhow!("blk.{}, expert {}: {}", key.0, key.1, panic_message(panic.as_ref()))));
            let mut state = self.lock();
            state.reading -= 1;
            state.freed.given_back += 1;
            let last = state.cache.put(key, part, got);
            self.stats.set_held(self.buffers + state.cache.used());
            drop(state);
            if last {
                self.arrived.notify_all();
            }
        }
    }

    /// Projection `part` of an expert, from the file onto the backend.
    fn read(&self, file: &GgufFile, (layer, expert): Key, part: usize) -> anyhow::Result<Tensor> {
        let layer = self.layers[layer].as_ref().context("a dense layer has no experts")?;
        let Projection { name, ggml_type, dims, bytes } = &layer.projections[part];
        // Exactly: the backend may keep the buffer as it is.
        let mut buffer: Vec<u8> = zeroed_vec(*bytes as usize).with_context(|| format!("{name}, expert {expert}"))?;
        let start = u64::from(expert) * bytes;
        let clocks = self.stats.clocks();
        let read = clocks.reading(|| file.read_tensor_range(name, start..start + bytes, &mut buffer));
        // Asked after the read, and before its error: another file written in this one's place
        // has other bytes here, or none.
        file.check_unchanged(name)?;
        read?;
        self.stats.count_read(*bytes);
        // The compute threads are not this one's to use.
        let place = || with_sequential(|| self.tables.place(self.backend.as_ref(), name, *ggml_type, dims, buffer.into(), None));
        let placed = clocks.placing(place);
        placed.with_context(|| format!("{name}, expert {expert}"))
    }
}
