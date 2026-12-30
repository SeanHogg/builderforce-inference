//! Experts read from the file when a token needs them, for a model larger than memory
//! (`docs/design/moe.md`, "Paging"). [`cache`] decides which stay, inside the budget; [`reader`]
//! has the threads that read and place the others.

mod cache;
mod reader;

use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{bail, ensure, Context};
use bfi_core::Backend;

use self::cache::{Cache, Held};
use self::reader::{Layer, Projection, Shared, State};
use super::paged_sizes::{ExpertSize, ExpertSizes};
use super::paged_stats::ExpertStats;
use super::spec::MoeSpec;
use super::store::{checked_stacks, Expert, ExpertStore, Stack};
use crate::weights::{placed_type, Tables, WeightSource};

/// The most reads in flight. An NVMe drive needs several to reach its speed; how many is not
/// measured yet.
const MAX_READERS: u64 = 8;
/// The share of a budget that read buffers may take, unless one buffer alone is more.
const BUFFER_SHARE: u64 = 8;
/// The passes over the model after which a use of an expert counts half. Not measured yet.
const HALF_LIFE_PASSES: usize = 32;

/// How a budget is divided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Room {
    budget: u64,
    readers: u64,
    /// For what the readers read into, one projection each.
    buffers: u64,
}

impl Room {
    /// Divide `budget` for the experts of a model, refusing one that is too small for it.
    pub(crate) fn of(sizes: &ExpertSizes, budget: u64) -> anyhow::Result<Self> {
        let Some(spare) = budget.checked_sub(sizes.min_budget) else {
            let mib = |bytes: u64| bytes.div_ceil(1 << 20);
            bail!(
                "{budget} bytes of memory for experts are too few: one token's experts of one layer need {} bytes ({} MiB)",
                sizes.min_budget,
                mib(sizes.min_budget)
            );
        };
        // The least budget has one buffer in it.
        let affordable = 1 + spare / sizes.largest_read;
        let readers = (budget / BUFFER_SHARE / sizes.largest_read).min(affordable).clamp(1, MAX_READERS);
        Ok(Self { budget, readers, buffers: readers * sizes.largest_read })
    }
}

/// The experts of a model whose file is larger than memory.
pub(crate) struct PagedExperts {
    shared: Arc<Shared>,
    n_expert: usize,
    readers: Vec<JoinHandle<()>>,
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
        let files = (0..room.readers).map(|_| src.file.reopened()).collect::<Result<Vec<_>, _>>();
        let files = files.with_context(|| format!("opening {} again to read experts", src.file.path.display()))?;

        let cache_bytes = room.budget - room.buffers;
        let half_life = HALF_LIFE_PASSES * layers.iter().flatten().count();
        let cache = Cache::new(cache_bytes, half_life as u64);
        // One token's experts of one layer always have room.
        let spare = cache_bytes.saturating_sub(sizes.min_budget - sizes.largest_read);
        let shared = Arc::new(Shared {
            layers,
            backend,
            tables: Tables::of(src.header()),
            stats: Arc::new(ExpertStats::new(room.budget, sizes.token_bytes).with_spare(spare).with_readers(room.readers)),
            cache_bytes,
            buffers: room.buffers,
            state: Mutex::new(State::new(cache)),
            work: Condvar::new(),
            arrived: Condvar::new(),
            #[cfg(test)]
            refused: Default::default(),
        });
        // Made first: dropped after a thread that did not start, it ends those that did.
        let mut paged = Self { shared, n_expert: spec.n_expert, readers: Vec::new() };
        for (i, file) in files.into_iter().enumerate() {
            let shared = Arc::clone(&paged.shared);
            let reader = std::thread::Builder::new().name(format!("bfi-experts-{i}"));
            let reader = reader.spawn(move || shared.read_until_closed(&file)).context("starting a thread that reads experts")?;
            paged.readers.push(reader);
        }
        Ok(paged)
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
    // Now, and not when a token first needs it.
    placed_type(&name, ggml_type)?;
    Ok(Projection { name, ggml_type, dims: [n_in as u64, n_out as u64], bytes })
}

impl ExpertStore for PagedExperts {
    /// Every missing expert's read is ordered before the first is waited for. A read that fails
    /// is the error of each caller that waits for it, and the next to ask reads again.
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        let placed = self.layer(layer).with_context(|| format!("blk.{layer} has no experts"))?.placed;
        if let Some(e) = experts.iter().find(|&&e| e as usize >= self.n_expert) {
            bail!("blk.{layer} has no expert {e}");
        }
        // Of the whole budget: some may have been given up since the caller saw the capacity.
        let room = self.fitting(layer, self.shared.cache_bytes);
        ensure!(experts.len() <= room, "blk.{layer}: {} experts asked for at once, with room for {room}", experts.len());
        let asked = Instant::now();
        let held: Vec<Held> = self.shared.ask(layer, experts, placed);
        // Without a read there was nothing to wait for, but room that other callers hold: not counted.
        let waits = held.iter().any(|held| matches!(held, Held::Arriving(_)));
        let got = held.into_iter().map(|held| self.shared.wait_for(held)).collect();
        if waits {
            self.shared.stats.clocks().waited(asked.elapsed());
        }
        got
    }

    fn capacity(&self, layer: usize) -> usize {
        self.fitting(layer, self.shared.cache_bytes_now())
    }
}

impl Drop for PagedExperts {
    fn drop(&mut self) {
        self.shared.close();
        for reader in self.readers.drain(..) {
            // Its panics are answers to callers, so it has none of its own.
            let _ = reader.join();
        }
    }
}
