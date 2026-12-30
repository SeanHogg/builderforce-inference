//! GPU busy time for a span of work: [`Gpu::busy_scope`].
//!
//! Built on CubeCL's own timestamp queries (`ComputeClient::profile`); CubeCL opens the
//! device with every feature the adapter offers, `TIMESTAMP_QUERY` included.
//! [`recorder`] cuts the span into segments CubeCL times correctly and [`union`] totals
//! them.
//!
//! What the number is: the time at least one of this `Gpu`'s compute passes was running,
//! overlaps counted once. Buffer copies (uploads, readbacks) are not in it, and a pass the
//! driver preempted for another program includes that wait.

mod guard;
#[cfg(test)]
mod loss_tests;
mod recorder;
#[cfg(test)]
mod scope_tests;
#[cfg(test)]
mod tests;
mod union;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use cubecl::profile::{Instant, TimingMethod};

use super::{Gpu, ResidentClient};
use guard::guarded;
use recorder::{Clock, Gate, Launch, SegmentTimer, Ticks};
use union::Interval;

/// The gate every launch of a [`Gpu`] passes through.
pub(super) type LaunchGate = Gate<Gpu>;

/// Taken BEFORE the device opens: the origin GPU timestamps are measured from, and the
/// dispatches CubeCL packs into one compute pass.
#[derive(Clone, Copy)]
pub(super) struct DeviceEpoch {
    at: Instant,
    tasks_max: usize,
}

impl DeviceEpoch {
    pub(super) fn now(options: &cubecl::wgpu::RuntimeOptions) -> Self {
        Self { at: Instant::now(), tasks_max: options.tasks_max }
    }

    pub(super) fn gate(self, client: &ResidentClient) -> LaunchGate {
        Gate::new(Clock {
            epoch: self.at,
            segment: self.tasks_max,
            // Without timestamp queries CubeCL would time by blocking on the queue.
            timestamps: client.properties().timing_method == TimingMethod::Device,
        })
    }
}

impl SegmentTimer for Gpu {
    type Queue = ResidentClient;

    fn queue(&self) -> &ResidentClient {
        &self.client
    }

    fn is_lost(&self) -> bool {
        self.health.is_lost()
    }

    /// Waits for CubeCL's device thread to enqueue the segment (not for the GPU).
    fn time(&self, launches: Vec<Launch<ResidentClient>>, epoch: Instant) -> Result<Ticks, String> {
        let mut held = Some(launches);
        let (slot, client) = (&mut held, self.client.clone());
        let profile = AssertUnwindSafe(|| self.client.profile(move || run(slot.take(), &client), "bfi busy segment"));
        // On a lost device CubeCL panics here (wasm cannot catch it: `is_lost` came first).
        let timed = catch_unwind(profile);
        // CubeCL refuses to start a profile (and never calls the closure) when the stream
        // already holds an error; the launches still have to happen.
        run(held.take(), &self.client);
        let timed = timed.map_err(|panic| self.lost_or_resume(panic).to_string())?;
        let ((), ticks) = timed.map_err(|e| format!("{e:?}"))?;
        let interval = async move { Interval::from_ticks(&ticks.resolve().await, epoch) };
        Ok(guarded(Box::pin(interval), self.health.clone()))
    }
}

fn run(launches: Option<Vec<Launch<ResidentClient>>>, client: &ResidentClient) {
    launches.into_iter().flatten().for_each(|launch| launch(client));
}

/// Times this [`Gpu`]'s work from [`Gpu::busy_scope`] to [`BusyScope::finish`]. Dropping it
/// unfinished stops the timing; no launch is lost. Only a step that panics or is cancelled
/// loses those it left held.
#[must_use = "a dropped scope measures nothing: call finish()"]
pub struct BusyScope {
    gpu: Gpu,
    recording: bool,
}

impl BusyScope {
    /// The time the GPU was running this scope's compute passes. Waits for the scope's own
    /// work only. `Some(ZERO)` when it launched nothing.
    ///
    /// `None` when it cannot be measured, never a partial number: the adapter has no
    /// timestamp queries, another scope was already open on this `Gpu`, more than 1024
    /// segments were unread at once, launches came from more than one thread, a step was given
    /// up with launches still held, a timestamp was unusable, or the device was lost.
    ///
    /// Browsers round timestamps (typically to 100 µs), so there the time is only that
    /// exact, and it is `None` too when over a tenth of the busy runs were too short to see.
    /// A browser device lost at the very moment a timestamp is read can still abort the
    /// module inside CubeCL, as it can in any readback.
    pub async fn finish(mut self) -> Option<Duration> {
        // Cleared first: once this waits, a newer scope may own the gate.
        if !std::mem::take(&mut self.recording) {
            return None;
        }
        let recorder = self.gpu.gate.close(&self.gpu)?;
        if self.gpu.is_lost() {
            return None;
        }
        recorder.total().await
    }
}

impl Drop for BusyScope {
    fn drop(&mut self) {
        if !self.recording {
            return;
        }
        let abandon = || self.gpu.gate.abandon(&self.gpu);
        // Dropped by a panic: another one escaping from a held launch would abort.
        if std::thread::panicking() {
            let _ = catch_unwind(AssertUnwindSafe(abandon));
            return;
        }
        abandon();
    }
}

impl Gpu {
    /// Start timing this `Gpu` and its clones. One scope at a time; a second one opened
    /// meanwhile finishes as `None` and leaves the first alone.
    ///
    /// Keep scopes short (one request, not the life of a server) and finish them. Decoding
    /// does not wait for the GPU to deliver timestamps, but while a scope is open:
    /// - launches are enqueued in batches of CubeCL's own size (32), and the memory of up
    ///   to one batch of temporaries is freed later than usual;
    /// - each batch costs a timestamp query pair, a 16-byte readback, one more queue
    ///   submission, and a wait for CubeCL's device thread to take the batch;
    /// - each [`Gpu::read_f32`] also asks CubeCL's device thread for the memory in use and
    ///   waits for the answer;
    /// - natively, CubeCL's poll thread keeps a core busy while a timestamp is unread. They
    ///   are read at every batch and after every readback.
    pub fn busy_scope(&self) -> BusyScope {
        BusyScope { gpu: self.clone(), recording: self.gate.open() }
    }

    /// Enqueue a kernel. It must own every tensor it uses: an open scope runs it later.
    pub(super) fn launch(&self, launch: impl FnOnce(&ResidentClient) + Send + 'static) {
        self.gate.launch(self, launch);
    }
}
