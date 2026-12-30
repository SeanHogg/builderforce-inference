//! Cutting a span of launches into timed segments.
//!
//! CubeCL's `profile` writes timestamps on the FIRST compute pass of the profiled work
//! only (cubecl-wgpu 0.10 `timings.rs`: a query set is attached when a profile token is
//! new), and it starts another pass every `tasks_max` dispatches and at every upload. One
//! `profile` over a whole forward pass would therefore time its first 32 dispatches and
//! drop the rest silently. So launches are held back and handed to `profile` in segments
//! of at most `tasks_max`, with no upload inside one: each segment is exactly one pass.
//!
//! Generic over the client so all of this is tested without a GPU.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};
use std::thread::ThreadId;
use std::time::Duration;

use cubecl::future::DynFut;
use cubecl::profile::Instant;
use parking_lot::Mutex;

use super::union::{BusyUnion, Interval};

/// Segments whose timestamps may be unread at once. They are read as they arrive, so only
/// a span that enqueues this much without the GPU catching up reaches it; the scope then
/// stops timing and reports `None`.
pub(crate) const MAX_PENDING_SEGMENTS: usize = 1024;

/// A held-back kernel launch.
pub(crate) type Launch<C> = Box<dyn FnOnce(&C) + Send>;

/// The interval of one segment, once the GPU delivered it; `None` when it never will.
pub(crate) type Ticks = DynFut<Option<Interval>>;

/// A device that can time a batch of launches.
pub(crate) trait SegmentTimer: Sized {
    /// What launches enqueue on.
    type Queue;
    fn queue(&self) -> &Self::Queue;
    /// The device is gone: nothing may be timed or read back any more.
    fn is_lost(&self) -> bool;
    /// Run every launch in order, whatever happens, and return the pass's interval. `Err`
    /// is a device error the launches (or work before them) raised.
    fn time(&self, launches: Vec<Launch<Self::Queue>>, epoch: Instant) -> Result<Ticks, String>;
}

/// The facts a device's timing depends on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clock {
    /// Taken before the device opened (see [`Interval::from_ticks`]).
    pub epoch: Instant,
    /// Dispatches CubeCL puts in one compute pass.
    pub segment: usize,
    /// The adapter has timestamp queries.
    pub timestamps: bool,
}

/// One segment's timestamps: arrived, or still on their way.
enum Pending {
    Arrived(Option<Interval>),
    Waiting(Ticks),
}

impl Pending {
    /// Poll without waiting. The first poll also starts the readback's buffer mapping.
    fn poll(&mut self) -> Poll<Option<Interval>> {
        if let Self::Waiting(f) = self {
            match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                Poll::Ready(i) => *self = Self::Arrived(i),
                Poll::Pending => return Poll::Pending,
            }
        }
        match self {
            Self::Arrived(i) => Poll::Ready(*i),
            Self::Waiting(_) => Poll::Pending,
        }
    }
}

pub(crate) struct Recorder<T: SegmentTimer> {
    held: Vec<Launch<T::Queue>>,
    pending: VecDeque<Pending>,
    busy: BusyUnion,
    /// CubeCL keeps a clock origin per calling thread, so intervals recorded on two
    /// threads cannot be compared.
    thread: Option<ThreadId>,
    valid: bool,
    /// The most segments unread at once: what the scope held in readback buffers.
    #[cfg(test)]
    pub(crate) peak_unread: usize,
}

impl<T: SegmentTimer> Recorder<T> {
    fn new(coarse_clock: bool) -> Self {
        Self {
            held: Vec::new(),
            pending: VecDeque::new(),
            busy: BusyUnion::new(coarse_clock),
            thread: None,
            valid: true,
            #[cfg(test)]
            peak_unread: 0,
        }
    }

    /// Enqueue the held launches as one timed segment (untimed once invalid).
    fn cut(&mut self, device: &T, epoch: Instant) -> Result<(), String> {
        let launches = std::mem::take(&mut self.held);
        if launches.is_empty() {
            return Ok(());
        }
        let here = std::thread::current().id();
        let moved = *self.thread.get_or_insert(here) != here;
        if moved || self.pending.len() >= MAX_PENDING_SEGMENTS || device.is_lost() {
            self.invalidate();
        }
        if !self.valid {
            launches.into_iter().for_each(|launch| launch(device.queue()));
            return Ok(());
        }
        // Invalid until the segment is timed: a caller may catch a panic from in there, and
        // the launches it lost must not leave a total that looks whole.
        self.valid = false;
        match device.time(launches, epoch) {
            Ok(ticks) => {
                self.valid = true;
                self.arrive(ticks);
                Ok(())
            }
            Err(e) => {
                self.invalidate();
                Err(e)
            }
        }
    }

    fn invalidate(&mut self) {
        self.valid = false;
        self.pending.clear();
    }

    /// Queue a segment and fold every one that has arrived, oldest first.
    fn arrive(&mut self, ticks: Ticks) {
        let mut newest = Pending::Waiting(ticks);
        let _ = newest.poll();
        self.pending.push_back(newest);
        self.fold();
        #[cfg(test)]
        {
            self.peak_unread = self.peak_unread.max(self.pending.len());
        }
    }

    /// Fold every segment that has arrived, oldest first, without waiting.
    fn fold(&mut self) {
        while let Some(Poll::Ready(arrived)) = self.pending.front_mut().map(Pending::poll) {
            let Some(i) = arrived else { return self.invalidate() };
            self.pending.pop_front();
            self.busy.add(i);
        }
    }

    /// Segments not folded yet.
    #[cfg(test)]
    pub(crate) fn unread(&self) -> usize {
        self.pending.len()
    }

    /// Await the segments still on their way and total them.
    pub(crate) async fn total(mut self) -> Option<Duration> {
        if !self.valid {
            return None;
        }
        while let Some(next) = self.pending.pop_front() {
            self.busy.add(match next {
                Pending::Arrived(i) => i,
                Pending::Waiting(ticks) => ticks.await,
            }?);
        }
        self.busy.total().map(Duration::from_nanos)
    }
}

/// The launch gate of one [`super::super::Gpu`] and its clones. Closed (the default), a
/// launch costs one atomic load here (and the caller's clones of the handles it owns);
/// open, launches are held and timed.
pub(crate) struct Gate<T: SegmentTimer> {
    open: AtomicBool,
    recorder: Mutex<Option<Recorder<T>>>,
    /// The first device error a timed segment raised. CubeCL hands it to the profile call
    /// and forgets it, so it is kept for the next readback to report.
    error: Mutex<Option<String>>,
    clock: Clock,
}

impl<T: SegmentTimer> Gate<T> {
    pub(crate) fn new(clock: Clock) -> Self {
        Self { open: AtomicBool::new(false), recorder: Mutex::new(None), error: Mutex::new(None), clock }
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Start recording. `false` when the adapter has no timestamps or a scope is open.
    pub(crate) fn open(&self) -> bool {
        let mut recorder = self.recorder.lock();
        if !self.clock.timestamps || recorder.is_some() {
            return false;
        }
        *recorder = Some(Recorder::new(cfg!(target_family = "wasm")));
        self.open.store(true, Ordering::Release);
        true
    }

    pub(crate) fn launch(&self, device: &T, launch: impl FnOnce(&T::Queue) + Send + 'static) {
        if !self.is_open() {
            return launch(device.queue());
        }
        let mut recorder = self.recorder.lock();
        match recorder.as_mut().filter(|r| r.valid) {
            Some(r) => {
                r.held.push(Box::new(launch));
                if r.held.len() >= self.clock.segment.max(1) {
                    self.cut(r, device);
                }
            }
            None => launch(device.queue()),
        }
    }

    /// Enqueue whatever is held: before anything that must come after it on the queue.
    pub(crate) fn settle(&self, device: &T) {
        if self.is_open() {
            if let Some(r) = self.recorder.lock().as_mut() {
                self.cut(r, device);
            }
        }
    }

    /// Fold the timestamps that have arrived. While one is unread CubeCL's poll thread
    /// spins, so this runs whenever the caller learns the GPU caught up.
    pub(crate) fn fold(&self) {
        if self.is_open() {
            if let Some(r) = self.recorder.lock().as_mut() {
                r.fold();
            }
        }
    }

    /// [`Self::settle`], then the device error a timed segment raised, once.
    pub(crate) fn settle_checked(&self, device: &T) -> Result<(), String> {
        self.settle(device);
        self.error.lock().take().map_or(Ok(()), Err)
    }

    /// Put back an error [`Self::settle_checked`] handed to a caller it does not belong to.
    pub(crate) fn keep_error(&self, error: Option<String>) {
        if error.is_some() {
            *self.error.lock() = error;
        }
    }

    /// Drop whatever is held without enqueueing it: the step it belongs to was given up. The
    /// span then has no total. With nothing held, all of it was enqueued and timed.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn discard_held(&self) {
        if !self.is_open() {
            return;
        }
        let held = match self.recorder.lock().as_mut() {
            Some(r) if !r.held.is_empty() => {
                r.invalidate();
                std::mem::take(&mut r.held)
            }
            _ => return,
        };
        // Unlocked: with the launches go the tensors they own.
        drop(held);
    }

    /// Stop recording, enqueueing what is held as the last segment.
    pub(crate) fn close(&self, device: &T) -> Option<Recorder<T>> {
        self.stop(device, true)
    }

    /// Stop recording for a scope nobody will finish: what is held is enqueued untimed.
    pub(crate) fn abandon(&self, device: &T) {
        self.stop(device, false);
    }

    fn stop(&self, device: &T, timed: bool) -> Option<Recorder<T>> {
        let mut slot = self.recorder.lock();
        let mut recorder = slot.take()?;
        // Closed before the last launches run: one that panics must not leave the gate open.
        self.open.store(false, Ordering::Release);
        if !timed {
            recorder.invalidate();
        }
        self.cut(&mut recorder, device);
        Some(recorder)
    }

    fn cut(&self, recorder: &mut Recorder<T>, device: &T) {
        if let Err(e) = recorder.cut(device, self.clock.epoch) {
            self.error.lock().get_or_insert(e);
        }
    }
}
