//! The model's one sequence: its KV cache is allocated at load and handed out as a state,
//! which gives it back when it is dropped, however the request ended.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{bail, Result};
use bfi_core::resident::{block_on, Gpu, Lane, ResidentError};

use super::error::{coded, SlotBusy};
use crate::state::{Saved, SeqState, SeqStore, StateCaps, StateRows};
use crate::Qwen3Resident;

/// The loaded model and whether its sequence is out.
pub(super) struct Core {
    /// Every call works on the stream of the load, whichever thread it comes from.
    lane: Lane,
    pub(super) caps: StateCaps,
    model: Mutex<Qwen3Resident>,
    out: AtomicBool,
    /// After `model`, whose buffers are free by then.
    _pool: Pool,
}

/// The lane's memory pool: what an unloaded model held goes back to the driver.
struct Pool(Lane, Gpu);

impl Drop for Pool {
    fn drop(&mut self) {
        if self.1.lost().is_none() {
            self.0.run(|| self.1.release_unused());
        }
    }
}

impl Core {
    /// `model` was loaded on the calling thread's lane.
    pub(super) fn new(model: Qwen3Resident) -> Arc<Self> {
        let lane = Lane::here();
        let _pool = Pool(lane, model.gpu().clone());
        Arc::new(Self { lane, caps: model.state_caps(), model: Mutex::new(model), out: AtomicBool::new(false), _pool })
    }

    /// `f` with the model. One a panic left behind is still whole: a sequence's length moves
    /// only after its work is enqueued, and each use sets it first.
    pub(super) fn with<T>(&self, f: impl FnOnce(&mut Qwen3Resident) -> T) -> T {
        let mut model = self.model.lock().unwrap_or_else(PoisonError::into_inner);
        self.lane.run(|| f(&mut model))
    }

    /// `f` on a sequence of `n` tokens. When it fails the sequence is those `n` again, and the
    /// device is ready for the next request.
    pub(super) fn attempt<T>(&self, n: usize, f: impl FnOnce(&mut Qwen3Resident) -> Result<T>) -> Result<T> {
        self.with(|model| {
            model.rewind(n);
            f(model).map_err(|e| {
                model.rewind(n);
                model.discard_failed_work();
                coded(e)
            })
        })
    }

    /// The sequence, empty.
    pub(super) fn claim(self: &Arc<Self>) -> Result<DeviceStore> {
        self.with(|model| match model.gpu().lost() {
            Some(why) => Err(coded(ResidentError::DeviceLost(why).into())),
            None if self.out.swap(true, Ordering::AcqRel) => Err(SlotBusy.into()),
            None => {
                model.rewind(0);
                Ok(DeviceStore { core: Arc::clone(self) })
            }
        })
    }
}

/// The sequence, out. Its rows are the model's own buffers.
pub(super) struct DeviceStore {
    pub(super) core: Arc<Core>,
}

impl Drop for DeviceStore {
    fn drop(&mut self) {
        self.core.out.store(false, Ordering::Release);
    }
}

impl SeqStore for DeviceStore {
    fn caps(&self) -> StateCaps {
        self.core.caps
    }

    /// A readback. One that fails is said here: the caller only learns there is no snapshot.
    fn snapshot(&self, n: usize) -> Option<Box<dyn StateRows>> {
        let read = self.core.with(|model| -> Result<_> {
            let rows = block_on(model.export_rows(n)).inspect_err(|_| model.discard_failed_work())?;
            Ok((rows, model.kv_snapshot_bytes(n)))
        });
        match read.map_err(coded) {
            Ok((rows, bytes)) => Some(Box::new(DeviceRows { core: Arc::clone(&self.core), rows, bytes })),
            Err(e) => {
                eprintln!("bfi: the GPU sequence was not cached: {e:#}");
                None
            }
        }
    }

    fn into_snapshot(self: Box<Self>, n: usize) -> Option<Box<dyn StateRows>> {
        self.snapshot(n)
    }

    fn snapshot_bytes(&self, n: usize) -> usize {
        self.core.with(|model| model.kv_snapshot_bytes(n))
    }

    fn can_page(&self, _n: usize) -> bool {
        false
    }

    fn page(&self, _n: usize, _rows: Range<usize>) -> Option<Box<dyn StateRows>> {
        None
    }

    fn checkpoint(&self) -> Result<Option<Saved>> {
        Ok(None)
    }

    fn roll_back(&mut self, _saved: Saved) -> bool {
        false
    }

    fn clear(&mut self) {
        self.core.with(|model| model.rewind(0));
    }
}

/// A sequence read back to host memory, as raw storage words: only this model takes them.
struct DeviceRows {
    core: Arc<Core>,
    rows: SeqState,
    bytes: usize,
}

impl StateRows for DeviceRows {
    fn caps(&self) -> StateCaps {
        self.core.caps
    }

    fn bytes(&self) -> usize {
        self.bytes
    }

    fn restore(&self, n: usize) -> Result<SeqState> {
        let store = self.core.claim()?;
        self.core.attempt(0, |model| block_on(model.restore_rows(&self.rows, n)))?;
        Ok(SeqState::new(n, Box::new(store)))
    }

    fn join(&self, _pages: &[&dyn StateRows], _n: usize) -> Result<SeqState> {
        bail!("a GPU sequence is not kept in pages")
    }
}
