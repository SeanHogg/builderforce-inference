//! Experts read from the file when a token needs them, for a model larger than memory
//! (`docs/design/moe.md`, "Paging"). [`cache`] decides which stay, inside the budget; [`reader`]
//! has the threads that read and place the others; [`pressure`] cuts the budget while other
//! programs need the memory.

mod cache;
mod pressure;
mod reader;

use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{bail, ensure, Context};
use bfi_core::Backend;
use bfi_gguf::TensorReader;

use self::cache::Cache;
pub use self::pressure::ExpertBudget;
use self::pressure::{Sharing, Watcher};
use self::reader::{Layer, Projection, Shared, State};
use super::paged_sizes::{ExpertSize, ExpertSizes};
use super::paged_stats::ExpertStats;
use super::spec::MoeSpec;
use super::stop::PassStopped;
use super::store::{checked_stacks, Expert, ExpertStore, Stack};
use crate::weights::{placed_type, WeightSource};

/// The most reads in flight. An NVMe drive needs several to reach its speed; how many is not
/// measured yet.
const MAX_READERS: u64 = 8;
/// The share of a budget that the readers' buffers may take, unless those of one are more.
const BUFFER_SHARE: u64 = 8;
/// The passes over the model after which a use of an expert counts half. Not measured yet.
const HALF_LIFE_PASSES: usize = 32;

impl ExpertSizes {
    /// The most memory that paging them can use: all of them, and every reader's buffer.
    pub fn max_budget(&self) -> u64 {
        self.memory_bytes.saturating_add(self.read_buffer.saturating_mul(MAX_READERS))
    }
}

/// How a budget is divided.
#[derive(Clone)]
pub(crate) struct Room {
    budget: u64,
    readers: u64,
    /// For what the readers read into, one projection each.
    buffers: u64,
    /// When other programs may cut the budget.
    shared: Option<Sharing>,
}

impl Room {
    /// Divide `budget` for the experts of a model, refusing one that is too small for it.
    pub(crate) fn of(sizes: &ExpertSizes, budget: impl Into<ExpertBudget>) -> anyhow::Result<Self> {
        let ExpertBudget { bytes: budget, shared } = budget.into();
        let Some(spare) = budget.checked_sub(sizes.min_budget) else {
            let mib = |bytes: u64| bytes.div_ceil(1 << 20);
            bail!(
                "{budget} bytes of memory for experts are too few: one token's experts of one layer need {} bytes ({} MiB)",
                sizes.min_budget,
                mib(sizes.min_budget)
            );
        };
        // The least budget has one reader's buffer in it.
        let each = sizes.read_buffer;
        let affordable = 1 + spare / each;
        let readers = (budget / BUFFER_SHARE / each).min(affordable).clamp(1, MAX_READERS);
        Ok(Self { budget, readers, buffers: readers * each, shared })
    }
}

/// The experts of a model whose file is larger than memory.
pub(crate) struct PagedExperts {
    shared: Arc<Shared>,
    n_expert: usize,
    readers: Vec<JoinHandle<()>>,
    /// Of a budget that other programs may cut, when the experts can do without a part of it.
    watcher: Option<Watcher>,
}

impl PagedExperts {
    /// Page the experts of `src`'s model of `n_layer` layers, whose rows are `n_embd` wide,
    /// through `room`. Every tensor's header is checked, and no byte of an expert is read. The
    /// file is the one that is open now, whatever its path holds later.
    pub(crate) fn open(
        src: &WeightSource<'_>,
        backend: Arc<dyn Backend>,
        spec: &MoeSpec,
        (n_layer, n_embd): (usize, usize),
        sizes: &ExpertSizes,
        room: Room,
    ) -> anyhow::Result<Self> {
        let layer = |(stacks, size): (Option<[Stack; 3]>, &Option<ExpertSize>)| -> anyhow::Result<Option<Layer>> {
            let (Some([gate, up, down]), Some(size)) = (stacks, size) else { return Ok(None) };
            let [gate_bytes, up_bytes, down_bytes] = size.parts;
            let projections = [projection(src, gate, gate_bytes)?, projection(src, up, up_bytes)?, projection(src, down, down_bytes)?];
            Ok(Some(Layer { projections, placed: size.placed }))
        };
        let stacks = checked_stacks(src.header(), spec, n_layer, n_embd)?;
        let layers = stacks.into_iter().zip(&sizes.layers).map(layer).collect::<anyhow::Result<Vec<_>>>()?;
        let readers = (0..room.readers).map(|_| TensorReader::new(src.file)).collect::<Result<Vec<_>, _>>();
        let readers = readers.with_context(|| format!("opening {} again to read experts", src.file.path.display()))?;

        let cache_bytes = room.budget - room.buffers;
        let half_life = HALF_LIFE_PASSES * layers.iter().flatten().count();
        let cache = Cache::new(cache_bytes, half_life as u64);
        // One token's experts of one layer always have room.
        let spare = cache_bytes.saturating_sub(sizes.min_budget - sizes.read_buffer);
        let shared = Arc::new(Shared {
            layers,
            backend,
            stats: Arc::new(ExpertStats::new(room.budget, sizes.token_bytes).with_spare(spare).with_readers(room.readers)),
            cache_bytes,
            buffers: room.buffers,
            read_buffer: sizes.read_buffer,
            state: Mutex::new(State::new(cache)),
            work: Condvar::new(),
            arrived: Condvar::new(),
            #[cfg(test)]
            refused: Default::default(),
        });
        // Made first: dropped after a thread that did not start, it ends those that did.
        let mut paged = Self { shared, n_expert: spec.n_expert, readers: Vec::new(), watcher: None };
        for (i, reader) in readers.into_iter().enumerate() {
            let shared = Arc::clone(&paged.shared);
            let thread = std::thread::Builder::new().name(format!("bfi-experts-{i}"));
            let thread = thread.spawn(move || shared.read_until_closed(reader)).context("starting a thread that reads experts")?;
            paged.readers.push(thread);
        }
        if let Some(sharing) = room.shared.filter(|_| spare > 0) {
            paged.watcher = Some(Watcher::start(Arc::clone(&paged.shared), sharing)?);
        }
        Ok(paged)
    }

    /// Whether other programs may cut the budget.
    #[cfg(test)]
    pub(crate) fn is_watched(&self) -> bool {
        self.watcher.is_some()
    }

    /// The counters, which outlive the experts.
    pub(crate) fn stats(&self) -> Arc<ExpertStats> {
        Arc::clone(&self.shared.stats)
    }

    fn layer(&self, layer: usize) -> Option<&Layer> {
        self.shared.layers.get(layer)?.as_ref()
    }

    /// How many experts of `layer` fit in `bytes`.
    fn fitting(&self, layer: usize, bytes: u64) -> usize {
        self.layer(layer).map_or(0, |layer| (bytes / layer.placed).min(self.n_expert as u64) as usize)
    }

    /// How often a caller found no room so far.
    #[cfg(test)]
    pub(crate) fn refused(&self) -> u64 {
        self.shared.refused.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// One expert's part, of `bytes`, of the checked stack `name`.
fn projection(src: &WeightSource<'_>, (name, [n_in, n_out, _]): Stack, bytes: u64) -> anyhow::Result<Projection> {
    let ggml_type = src.file.tensor_info(&name)?.ggml_type;
    // A type nobody reads is refused now, and not when a token first needs it.
    let (_, dtype) = placed_type(&name, ggml_type)?;
    Ok(Projection { name, ggml_type, dtype, dims: [n_in as u64, n_out as u64], bytes })
}

impl ExpertStore for PagedExperts {
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        let mut got = Vec::with_capacity(experts.len());
        self.each(layer, experts, &mut |expert| {
            got.push(expert);
            Ok(())
        })?;
        Ok(got)
    }

    /// Every missing expert's read is ordered before the first is waited for. A read that fails
    /// is the error of each caller that waits for it, and the next to ask reads again.
    fn each(&self, layer: usize, experts: &[u32], run: &mut dyn FnMut(Arc<Expert>) -> anyhow::Result<()>) -> anyhow::Result<()> {
        let placed = self.layer(layer).with_context(|| format!("blk.{layer} has no experts"))?.placed;
        if let Some(e) = experts.iter().find(|&&e| e as usize >= self.n_expert) {
            bail!("blk.{layer} has no expert {e}");
        }
        // Of the whole budget: some may have been given up since the caller saw the capacity.
        let room = self.fitting(layer, self.shared.cache_bytes);
        ensure!(experts.len() <= room, "blk.{layer}: {} experts asked for at once, with room for {room}", experts.len());
        let stop = self.shared.stats.stop_check();
        let go_on = || if stop.as_ref().is_some_and(|stop| stop()) { Err(PassStopped) } else { Ok(()) };
        // Before any read is ordered for a pass that ends here.
        go_on()?;
        // `since` is when the caller began to stand still: once there was room for what it asked, or
        // once it had run an expert.
        let (asked, mut since) = self.shared.ask(layer, experts, placed);
        for held in asked {
            let expert = self.shared.wait_for(held, since)?;
            go_on()?;
            run(expert)?;
            since = Instant::now();
        }
        Ok(())
    }

    fn capacity(&self, layer: usize) -> usize {
        self.fitting(layer, self.shared.cache_bytes_now())
    }
}

impl Drop for PagedExperts {
    fn drop(&mut self) {
        self.shared.close();
        drop(self.watcher.take());
        for reader in self.readers.drain(..) {
            // Its panics are answers to callers, so it has none of its own.
            let _ = reader.join();
        }
    }
}
