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

/// A client that can time a batch of launches on the GPU.
pub(crate) trait SegmentTimer: Sized {
    /// Run every launch in order, whatever happens, and return the pass's interval. `Err`
    /// is a device error the launches (or work before them) raised.
    fn time(&self, launches: Vec<Launch<Self>>, epoch: Instant) -> Result<DynFut<Interval>, String>;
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

/// One segment's timestamps: read back, or still on their way.
enum Pending {
    Ready(Interval),
    Waiting(DynFut<Interval>),
}

impl Pending {
    /// Poll without waiting. The first poll also starts the readback's buffer mapping.
    fn poll(&mut self) -> Option<Interval> {
        match self {
            Self::Ready(i) => Some(*i),
            Self::Waiting(f) => match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                Poll::Ready(i) => Some(i),
                Poll::Pending => None,
            },
        }
    }
}

pub(crate) struct Recorder<C> {
    held: Vec<Launch<C>>,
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

impl<C: SegmentTimer> Recorder<C> {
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
    fn cut(&mut self, client: &C, epoch: Instant) -> Result<(), String> {
        let launches = std::mem::take(&mut self.held);
        if launches.is_empty() {
            return Ok(());
        }
        let here = std::thread::current().id();
        if *self.thread.get_or_insert(here) != here || self.pending.len() >= MAX_PENDING_SEGMENTS {
            self.invalidate();
        }
        if !self.valid {
            launches.into_iter().for_each(|launch| launch(client));
            return Ok(());
        }
        match client.time(launches, epoch) {
            Ok(ticks) => {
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
    fn arrive(&mut self, ticks: DynFut<Interval>) {
        let mut newest = Pending::Waiting(ticks);
        if let Some(i) = newest.poll() {
            newest = Pending::Ready(i);
        }
        self.pending.push_back(newest);
        while let Some(i) = self.pending.front_mut().and_then(Pending::poll) {
            self.pending.pop_front();
            self.busy.add(i);
        }
        #[cfg(test)]
        {
            self.peak_unread = self.peak_unread.max(self.pending.len());
        }
    }

    /// Await the segments still on their way and total them.
    pub(crate) async fn total(mut self) -> Option<Duration> {
        if !self.valid {
            return None;
        }
        while let Some(next) = self.pending.pop_front() {
            self.busy.add(match next {
                Pending::Ready(i) => i,
                Pending::Waiting(ticks) => ticks.await,
            });
        }
        self.busy.total().map(Duration::from_nanos)
    }
}

/// The launch gate of one [`super::super::Gpu`] and its clones. Closed (the default), a
/// launch costs one atomic load; open, launches are held and timed.
pub(crate) struct Gate<C> {
    open: AtomicBool,
    recorder: Mutex<Option<Recorder<C>>>,
    /// The first device error a timed segment raised. CubeCL hands it to the profile call
    /// and forgets it, so it is kept for the next readback to report.
    error: Mutex<Option<String>>,
    clock: Clock,
}

impl<C: SegmentTimer> Gate<C> {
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

    pub(crate) fn launch(&self, client: &C, launch: impl FnOnce(&C) + Send + 'static) {
        if !self.is_open() {
            return launch(client);
        }
        let mut recorder = self.recorder.lock();
        match recorder.as_mut().filter(|r| r.valid) {
            Some(r) => {
                r.held.push(Box::new(launch));
                if r.held.len() >= self.clock.segment.max(1) {
                    self.cut(r, client);
                }
            }
            None => launch(client),
        }
    }

    /// Enqueue whatever is held: before anything that must come after it on the queue.
    pub(crate) fn settle(&self, client: &C) {
        if self.is_open() {
            if let Some(r) = self.recorder.lock().as_mut() {
                self.cut(r, client);
            }
        }
    }

    /// [`Self::settle`], then the device error a timed segment raised, once.
    pub(crate) fn settle_checked(&self, client: &C) -> Result<(), String> {
        self.settle(client);
        self.error.lock().take().map_or(Ok(()), Err)
    }

    /// Stop recording, enqueueing what is held.
    pub(crate) fn close(&self, client: &C) -> Option<Recorder<C>> {
        let mut slot = self.recorder.lock();
        let mut recorder = slot.take()?;
        self.cut(&mut recorder, client);
        self.open.store(false, Ordering::Release);
        Some(recorder)
    }

    fn cut(&self, recorder: &mut Recorder<C>, client: &C) {
        if let Err(e) = recorder.cut(client, self.clock.epoch) {
            self.error.lock().get_or_insert(e);
        }
    }
}
