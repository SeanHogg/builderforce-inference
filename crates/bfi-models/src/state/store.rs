//! What a sequence's memory can do, whatever it lives in: [`SeqStore`] is the live memory
//! behind a [`SeqState`], [`StateRows`] a snapshot of it. Both declare [`StateCaps`], so an
//! engine or a cache asks for a capability and never for a device.

use std::any::Any;
use std::ops::Range;

use super::SeqState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCaps {
    pub rewind: Rewind,
    pub snapshot: Snapshot,
}

/// Whether a sequence can drop its last tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rewind {
    /// By moving the length back: rows past it are overwritten.
    InPlace,
    /// Not at all: a recurrent state folds every token in.
    No,
}

/// Where a snapshot of a sequence is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snapshot {
    /// The rows are host memory: a memcpy.
    Host,
    /// The rows are device memory: keeping them on the host costs a readback.
    Device,
    /// The state cannot be copied out.
    No,
}

/// What a rewind cannot bring back, in the store's own form.
pub type Saved = Box<dyn Any + Send + Sync>;

/// The memory of one sequence. The length is [`SeqState::n`], not the store's: a rewind in
/// place changes nothing here. No method has a default, so a new store decides every one.
pub trait SeqStore: Any + Send + Sync {
    fn caps(&self) -> StateCaps;
    /// The first `n` tokens, copied; `None` where the store cannot be copied out
    /// ([`Snapshot::No`]) or the memory for the copy cannot be had. Then it is not cached.
    fn snapshot(&self, n: usize) -> Option<Box<dyn StateRows>>;
    /// [`Self::snapshot`] of a finished sequence: moves the buffers where it can.
    fn into_snapshot(self: Box<Self>, n: usize) -> Option<Box<dyn StateRows>>;
    /// [`StateRows::bytes`] of `snapshot(n)`, without the copy.
    fn snapshot_bytes(&self, n: usize) -> usize;
    /// Whether [`Self::page`] can cut any rows out of this `n`-token sequence.
    fn can_page(&self, n: usize) -> bool;
    /// Rows `rows` of this `n`-token sequence on their own, copied. `None` as for
    /// [`Self::snapshot`]: after [`Self::can_page`], for want of memory.
    fn page(&self, n: usize, rows: Range<usize>) -> Option<Box<dyn StateRows>>;
    /// What [`Self::roll_back`] needs to undo the tokens forwarded from here on; `None`
    /// when a rewind in place undoes them. An error when the memory for it cannot be had.
    fn checkpoint(&self) -> anyhow::Result<Option<Saved>>;
    /// Put a [`Self::checkpoint`] back. False, changing nothing, for another store's.
    fn roll_back(&mut self, saved: Saved) -> bool;
    /// Start over, as newly allocated, in the memory it has.
    fn clear(&mut self);
}

/// Rows of a sequence kept outside it (a prefix-cache entry or page). They rebuild a
/// state without the model.
pub trait StateRows: Any + Send + Sync {
    /// The capabilities of the state they came from.
    fn caps(&self) -> StateCaps;
    /// Bytes held.
    fn bytes(&self) -> usize;
    /// A state of the first `n` tokens, with the room a sequence of that length has, but no more
    /// than the one snapshotted had. An error, and no state, when that memory cannot be had.
    fn restore(&self, n: usize) -> anyhow::Result<SeqState>;
    /// The `n`-token state `pages` hold end to end, the last of them being `self`. An error
    /// as for [`Self::restore`], or when they are not pages of one kind of store.
    fn join(&self, pages: &[&dyn StateRows], n: usize) -> anyhow::Result<SeqState>;
}

/// A point of a sequence that [`SeqState::roll_back`] returns to.
pub struct Checkpoint {
    pub(super) n: usize,
    pub(super) saved: Option<Saved>,
}
