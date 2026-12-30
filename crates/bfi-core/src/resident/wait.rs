//! Waiting for a device that may be lost meanwhile.
//!
//! A lost device breaks CubeCL 0.10 in two ways. Its blocking calls (`flush`, `sync`,
//! `read_async`, `memory_usage`) and its readback futures PANIC on the caller, because
//! `wgpu::Device::poll` panics on CubeCL's own threads. And once its poll thread died that
//! way nobody polls the device again, so a wait that had already begun never ends.
//!
//! So every wait goes through [`Watched`]: the loss wakes it, a panic is caught and (when
//! the device is gone) becomes [`ResidentError::DeviceLost`], and [`LIMIT`] ends a wait
//! whose loss was never signalled. A panic on a healthy device is a bug and goes on.
//!
//! What this cannot end is a driver call that never returns: it blocks the calling thread
//! inside the poll itself. And in a browser a panic aborts the module, so there only the
//! check before each poll protects.

use std::any::Any;
use std::future::Future;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::pin::{pin, Pin};
use std::task::{Context, Poll};
use std::time::Duration;

use cubecl::profile::Instant;

use super::health::DeviceHealth;
use super::waited::Waited;
use super::{Gpu, ResidentError};

/// How long one wait may last before the device counts as lost. Only a backstop: a driver
/// that resets a hung GPU does so within seconds (Windows after 2 s, amdgpu after 10 s) and
/// wgpu then reports the loss. CubeCL lets at most 512 dispatches be outstanding, about one
/// token of a 28-layer model, so 10 minutes is far beyond the slowest software adapter.
/// A prefill waits once per chunk, not once per prompt. A shader compiling holds up the
/// call that launches it, inside one poll, and one poll counts for two rechecks at most.
pub(super) const LIMIT: Duration = Duration::from_secs(600);

/// How often whoever drives a wait must poll it again although nothing woke it, for
/// [`LIMIT`] to be seen: [`block_on`] does natively, `bfi-web` with a timer.
pub const RECHECK: Duration = Duration::from_secs(5);

/// How often to look for a loss that explains a failure, 10 ms apart. An error that names its
/// own cause (out of memory, say) is held up as briefly as possible.
const LOOKS_AFTER_ERROR: u32 = 20;
/// A panic taken for a bug costs the host its worker, so the driver gets 3 s to report the
/// loss. A JUDGEMENT: how late drivers report one is not measured.
const LOOKS_AFTER_PANIC: u32 = 300;

/// Why a wait ended without its answer.
pub(super) enum Stopped {
    Lost(String),
    Panicked(Box<dyn Any + Send>),
}

/// `wait`, ended early when the device is lost, the wait panics, or it exceeds its limit
/// (which marks the device lost).
pub(super) struct Watched<F> {
    wait: F,
    health: DeviceHealth,
    ticket: Option<u64>,
    limit: Duration,
    waited: Waited,
}

impl<F> Watched<F> {
    pub(super) fn new(wait: F, health: DeviceHealth) -> Self {
        Self::within(LIMIT, wait, health)
    }

    /// A wait with a limit of its own.
    pub(super) fn within(limit: Duration, wait: F, health: DeviceHealth) -> Self {
        Self { wait, health, ticket: None, limit, waited: Waited::new(RECHECK, Instant::now()) }
    }
}

impl<F: Future + Unpin> Future for Watched<F> {
    type Output = Result<F::Output, Stopped>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let me = &mut *self;
        // Registered with the check, and both before the poll: a loss at any moment
        // after this wakes us.
        if let Some(why) = me.health.lost_or_wake(&mut me.ticket, cx.waker()) {
            return Poll::Ready(Err(Stopped::Lost(why)));
        }
        // On wasm a panic aborts, and this only passes the poll through.
        match catch_unwind(AssertUnwindSafe(|| Pin::new(&mut me.wait).poll(cx))) {
            Ok(Poll::Ready(answer)) => return Poll::Ready(Ok(answer)),
            Err(panic) => return Poll::Ready(Err(Stopped::Panicked(panic))),
            Ok(Poll::Pending) => {}
        }
        if me.waited.look(Instant::now()) < me.limit {
            return Poll::Pending;
        }
        let why = format!("no answer for {} s", me.limit.as_secs());
        me.health.mark_lost(why.clone());
        Poll::Ready(Err(Stopped::Lost(why)))
    }
}

impl<F> Drop for Watched<F> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket {
            self.health.forget(ticket);
        }
    }
}

impl Gpu {
    /// Await the device's answer.
    pub(super) async fn wait<F: Future>(&self, answer: F) -> Result<F::Output, ResidentError> {
        let answer = pin!(answer);
        Watched::new(answer, self.health.clone()).await.map_err(|stopped| self.stopped(stopped))
    }

    /// The error of a wait that ended without its answer.
    pub(super) fn stopped(&self, stopped: Stopped) -> ResidentError {
        match stopped {
            Stopped::Lost(why) => ResidentError::DeviceLost(why),
            Stopped::Panicked(panic) => self.lost_or_resume(panic),
        }
    }

    /// A CubeCL call that blocks for the device thread's answer.
    pub(super) fn ask<T>(&self, call: impl FnOnce() -> T) -> Result<T, ResidentError> {
        self.ensure_alive()?;
        catch_unwind(AssertUnwindSafe(call)).map_err(|panic| self.lost_or_resume(panic))
    }

    /// The loss behind `error`, when that is what caused it.
    pub(super) fn lost_or(&self, error: ResidentError) -> ResidentError {
        self.confirm_loss(LOOKS_AFTER_ERROR).unwrap_or(error)
    }

    pub(super) fn lost_or_resume(&self, panic: Box<dyn Any + Send>) -> ResidentError {
        self.confirm_loss(LOOKS_AFTER_PANIC).unwrap_or_else(|| resume_unwind(panic))
    }

    /// Something failed: was the device lost? wgpu reports a destroyed device only from a
    /// later poll, and its callback may still be running on another thread.
    #[cfg_attr(target_family = "wasm", allow(unused_variables))]
    fn confirm_loss(&self, looks: u32) -> Option<ResidentError> {
        #[cfg(not(target_family = "wasm"))]
        for _ in 0..looks {
            if self.health.is_lost() {
                break;
            }
            // Polling a lost device panics.
            let _ = catch_unwind(AssertUnwindSafe(|| self.probe_device.poll(wgpu::PollType::Poll)));
            std::thread::sleep(Duration::from_millis(10));
        }
        self.ensure_alive().err()
    }
}

/// Drive a resident future (e.g. [`Gpu::read_f32`]) to completion. Native only:
/// on wasm32 the browser cannot block, so callers `.await` instead.
#[cfg(not(target_family = "wasm"))]
pub fn block_on<F: Future>(f: F) -> F::Output {
    block_on_every(RECHECK, f)
}

/// Poll `f` when it is woken, and at least once every `recheck`.
#[cfg(not(target_family = "wasm"))]
fn block_on_every<F: Future>(recheck: Duration, f: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Wake, Waker};
    use std::thread::{self, Thread};

    struct Unpark(Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut f = pin!(f);
    loop {
        if let Poll::Ready(answer) = f.as_mut().poll(&mut cx) {
            return answer;
        }
        thread::park_timeout(recheck);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[path = "wait_tests.rs"]
mod tests;
