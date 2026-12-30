//! One engine at a time from a step's first launch to the read of the errors it raised.
//!
//! wgpu reports an uncaptured error to the device, not to who caused it, and the engines of a
//! process share the device. Without turns one engine takes another's out-of-memory error, and
//! the other goes on with buffers that do not exist.
//!
//! Turns are given first come, first served, so an engine that decodes does not shut out one
//! that waits. A turn is awaited, never blocked on, and it ends when its guard drops: at an
//! error, a panic or a cancelled future too. One that ended without [`Turn::end`] may still
//! raise errors, so the next one first waits for that work and drops them. The launches an open
//! busy scope still holds of it are never enqueued: that would be after its turn. The one rule:
//! no step starts within a step. Native only: in a browser error scopes tell whose an error is.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use parking_lot::Mutex;

use super::busy::LaunchGate;
use super::wait::{Watched, LIMIT};
use super::{Gpu, Lane, ResidentError};

/// The most often one turn waits for the device: for work whose errors nobody read, for its
/// own answer, and for the rest of its work when that answer failed.
const WAITS: u32 = 3;

/// Whose turn it is on one device.
#[derive(Clone, Default)]
pub(super) struct Turns(Arc<Mutex<Line>>);

#[derive(Default)]
struct Line {
    taken: bool,
    waiting: VecDeque<(u64, Waker)>,
    last_ticket: u64,
    /// Where the turns worked whose errors nobody read.
    unread: Vec<Lane>,
}

impl Line {
    /// Who is next, if they can go now.
    fn next(&self) -> Option<Waker> {
        self.waiting.front().filter(|_| !self.taken).map(|(_, waker)| waker.clone())
    }
}

/// The device's errors are this step's until this drops.
pub(super) struct Turn {
    turns: Turns,
    /// Where its work goes.
    lane: Lane,
    /// What its launches pass through, once its step may start.
    gate: Option<Arc<LaunchGate>>,
    read: bool,
}

impl Turn {
    fn new(turns: Turns) -> Self {
        Self { turns, lane: Lane::here(), gate: None, read: false }
    }

    /// Every error of this turn's work is read.
    pub(super) fn end(mut self) {
        self.read = true;
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        // Before the next one goes.
        if let Some(gate) = self.gate.as_ref().filter(|_| !self.read) {
            gate.discard_held();
        }
        let next = {
            let mut line = self.turns.0.lock();
            line.taken = false;
            if !self.read && !line.unread.contains(&self.lane) {
                line.unread.push(self.lane);
            }
            line.next()
        };
        // Unlocked: a waker may poll (and lock) at once.
        next.into_iter().for_each(Waker::wake);
    }
}

/// A place in the line.
struct Queued {
    turns: Turns,
    ticket: u64,
    /// The turns before this one.
    ahead: u32,
}

impl Turns {
    /// The turn, when nobody has it or waits for it.
    fn take_free(&self) -> Option<Turn> {
        let mut line = self.0.lock();
        if line.taken || !line.waiting.is_empty() {
            return None;
        }
        line.taken = true;
        Some(Turn::new(self.clone()))
    }

    fn queue(&self) -> Queued {
        let mut line = self.0.lock();
        line.last_ticket += 1;
        let (ticket, ahead) = (line.last_ticket, line.waiting.len() as u32 + 1);
        line.waiting.push_back((ticket, Waker::noop().clone()));
        Queued { turns: self.clone(), ticket, ahead }
    }
}

impl Future for Queued {
    type Output = Turn;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Turn> {
        let mut line = self.turns.0.lock();
        if !line.taken && line.waiting.front().is_some_and(|(ticket, _)| *ticket == self.ticket) {
            line.waiting.pop_front();
            line.taken = true;
            return Poll::Ready(Turn::new(self.turns.clone()));
        }
        if let Some((_, waker)) = line.waiting.iter_mut().find(|(ticket, _)| *ticket == self.ticket) {
            waker.clone_from(cx.waker());
        }
        Poll::Pending
    }
}

/// Given up, perhaps after it was woken: the next one goes.
impl Drop for Queued {
    fn drop(&mut self) {
        let next = {
            let mut line = self.turns.0.lock();
            line.waiting.retain(|(ticket, _)| *ticket != self.ticket);
            line.next()
        };
        next.into_iter().for_each(Waker::wake);
    }
}

impl Gpu {
    /// This engine's turn on the device; an error once the device is lost, also while waiting.
    ///
    /// Alone on the device it costs a few uncontended locks. At the limit of any wait of a step
    /// the device is lost. So a longer wait than those of everyone ahead means that a driver
    /// call never returned: the device is lost to this engine too.
    ///
    /// Every error of earlier turns is recorded by now; the step drops it before its own work.
    pub(super) async fn turn(&self) -> Result<Turn, ResidentError> {
        self.ensure_alive()?;
        let mut turn = match self.health.turns.take_free() {
            Some(turn) => turn,
            None => {
                let queued = self.health.turns.queue();
                let limit = LIMIT * WAITS * (queued.ahead + 1);
                Watched::within(limit, queued, self.health.clone()).await.map_err(|stopped| self.stopped(stopped))?
            }
        };
        // Kept in the line until all of it is waited for: this turn may be given up too.
        let unread = turn.turns.0.lock().unread.clone();
        if !unread.is_empty() {
            for lane in unread {
                let _ = self.flush_and_sync(lane).await?;
            }
            self.ensure_alive()?;
            turn.turns.0.lock().unread.clear();
        }
        turn.gate = Some(Arc::clone(&self.gate));
        Ok(turn)
    }
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;
