//! Total covered time of a stream of GPU intervals, in constant memory.
//!
//! Pure: no GPU types beyond CubeCL's `ProfileTicks` conversion, tested without a device.

use cubecl::profile::{Instant, ProfileTicks};

/// One timed GPU pass, in nanoseconds since the device's epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interval {
    pub start: u64,
    pub end: u64,
}

impl Interval {
    /// `epoch` must be taken before the device opened: CubeCL places every GPU timestamp
    /// after the moment its stream was created.
    pub(crate) fn from_ticks(ticks: &ProfileTicks, epoch: Instant) -> Self {
        Self {
            start: ticks.start_duration_since(epoch).as_nanos() as u64,
            end: ticks.end_duration_since(epoch).as_nanos() as u64,
        }
    }

    fn len(&self) -> u64 {
        self.end - self.start
    }
}

/// The union of intervals that arrive in roughly submission order. Overlaps count once.
///
/// Only the newest covered run stays open, so memory does not grow with the span. A
/// timestamp that cannot be placed exactly (a clock that ran backwards, a stale or unwritten
/// query, a pass starting inside time already closed) makes the total `None` for good: the
/// answer is absent rather than low. On a coarse clock it is exact to the clock's step, and
/// absent when more than one busy run in [`UNSEEN_SHARE`] was too short for it to see.
const UNSEEN_SHARE: u64 = 10;

#[derive(Debug, Default)]
pub(crate) struct BusyUnion {
    /// A clock quantised to around 100 µs (browsers): a short pass may read as zero long.
    coarse_clock: bool,
    closed: u64,
    closed_until: u64,
    /// Closed runs, and how many of them read as zero long.
    runs: u64,
    unseen: u64,
    open: Option<Interval>,
    last: Option<Interval>,
    unplaceable: bool,
}

impl BusyUnion {
    pub(crate) fn new(coarse_clock: bool) -> Self {
        Self { coarse_clock, ..Self::default() }
    }

    pub(crate) fn add(&mut self, i: Interval) {
        if self.unplaceable || !self.placeable(i) {
            self.unplaceable = true;
            return;
        }
        self.last = Some(i);
        self.open = Some(match self.open {
            None => i,
            Some(o) if i.start > o.end => {
                self.close(o);
                i
            }
            Some(o) if i.end < o.start => {
                self.close(i);
                o
            }
            Some(o) => Interval { start: o.start.min(i.start), end: o.end.max(i.end) },
        });
    }

    fn placeable(&self, i: Interval) -> bool {
        // Start 0 is a timestamp clamped to the epoch; a repeated pair is a query the
        // driver never rewrote.
        let ordered = i.start > 0 && i.end >= i.start && i.start >= self.closed_until;
        let empty = i.end == i.start;
        ordered && if empty { self.coarse_clock } else { self.last != Some(i) }
    }

    fn close(&mut self, i: Interval) {
        self.closed += i.len();
        self.closed_until = i.end;
        self.runs += 1;
        self.unseen += u64::from(i.len() == 0);
    }

    /// Covered nanoseconds: `Some(0)` when nothing was added, `None` when an interval could
    /// not be placed or too many runs were shorter than the clock can see.
    pub(crate) fn total(&self) -> Option<u64> {
        let total = self.closed + self.open.map_or(0, |o| o.len());
        let runs = self.runs + u64::from(self.open.is_some());
        let unseen = self.unseen + u64::from(self.open.is_some_and(|o| o.len() == 0));
        (!self.unplaceable && unseen * UNSEEN_SHARE <= runs).then_some(total)
    }
}
