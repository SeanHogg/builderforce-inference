//! Timing one device on a short, fixed piece of work.

use std::time::{Duration, Instant};

use anyhow::Result;

use super::decision::Rates;

/// Tokens per prefill chunk.
pub const CHUNK_TOKENS: usize = 64;
const MAX_CHUNKS: usize = 4;
const MAX_STEPS: usize = 16;
/// The time after which a timed phase starts no other step.
const PHASE_CAP: Duration = Duration::from_millis(1500);

/// The tokens a contender must have room for: the warm-up's and the timed ones.
pub const PROBE_CONTEXT: usize = CHUNK_TOKENS + 1 + MAX_CHUNKS * CHUNK_TOKENS + MAX_STEPS;

/// The model loaded on one device. Each call returns when the device has finished: a GPU's
/// after a readback, not after the enqueue.
pub trait Contender {
    /// One chunk of [`CHUNK_TOKENS`] and one decode step, not timed: they bring the weights
    /// into memory and compile the pipelines.
    fn warm_up(&mut self) -> Result<()>;
    /// Appends `tokens` valid ids to the sequence, as one prefill chunk.
    fn prefill(&mut self, tokens: usize) -> Result<()>;
    /// One token as serving does it: the forward, the logits on the host, the greedy choice.
    fn decode_step(&mut self) -> Result<()>;
}

/// The time since some fixed moment.
pub trait Clock {
    fn now(&self) -> Duration;
}

pub struct SystemClock(Instant);

impl Default for SystemClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }
}

/// The speeds of `contender`.
pub fn measure(contender: &mut dyn Contender, clock: &dyn Clock) -> Result<Rates> {
    contender.warm_up()?;
    let chunks = per_second(clock, MAX_CHUNKS, || contender.prefill(CHUNK_TOKENS))?;
    let decode = per_second(clock, MAX_STEPS, || contender.decode_step())?;
    Ok(Rates { prefill: chunks * CHUNK_TOKENS as f64, decode })
}

/// How many `step`s run in a second, from at most `max_steps` of them and at least one.
/// Infinite when the clock did not move, which no decision takes for a speed.
fn per_second(clock: &dyn Clock, max_steps: usize, mut step: impl FnMut() -> Result<()>) -> Result<f64> {
    let start = clock.now();
    let mut done = 0;
    loop {
        step()?;
        done += 1;
        let elapsed = clock.now().saturating_sub(start);
        if done == max_steps || elapsed >= PHASE_CAP {
            return Ok(done as f64 / elapsed.as_secs_f64());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_choice::fakes::{FakeClock, FakeContender};

    #[test]
    fn a_fast_device_runs_the_whole_work_and_its_warm_up_is_not_timed() {
        let clock = FakeClock::default();
        let mut device = FakeContender::new(&clock, 100, 10);
        let rates = measure(&mut device, &clock).unwrap();
        assert_eq!((device.warm_ups, device.chunks, device.steps), (1, 4, 16));
        assert!((rates.prefill - 640.0).abs() < 1e-6 && (rates.decode - 100.0).abs() < 1e-6, "{rates:?}");
    }

    #[test]
    fn a_slow_phase_stops_at_the_cap_and_the_next_has_its_own() {
        let clock = FakeClock::default();
        // Chunks end at 0.8 and 1.6 s; steps at 0.5, 1.0 and 1.5 s.
        let mut device = FakeContender::new(&clock, 800, 500);
        let rates = measure(&mut device, &clock).unwrap();
        assert_eq!((device.chunks, device.steps), (2, 3));
        assert!((rates.prefill - 80.0).abs() < 1e-6 && (rates.decode - 2.0).abs() < 1e-6, "{rates:?}");
    }

    #[test]
    fn a_step_longer_than_the_cap_is_measured_once() {
        let clock = FakeClock::default();
        let mut device = FakeContender::new(&clock, 64_000, 4_000);
        let rates = measure(&mut device, &clock).unwrap();
        assert_eq!((device.chunks, device.steps), (1, 1));
        assert!((rates.prefill - 1.0).abs() < 1e-6 && (rates.decode - 0.25).abs() < 1e-6, "{rates:?}");
    }

    #[test]
    fn a_clock_that_stands_still_gives_no_usable_rate() {
        let clock = FakeClock::default();
        assert!(!measure(&mut FakeContender::new(&clock, 0, 0), &clock).unwrap().usable());
    }

    #[test]
    fn a_failed_step_ends_the_measurement() {
        let clock = FakeClock::default();
        let mut device = FakeContender::new(&clock, 100, 10);
        device.fails = Some("out of memory");
        assert_eq!(measure(&mut device, &clock).unwrap_err().to_string(), "out of memory");
    }

    #[test]
    fn the_context_holds_every_token_of_a_probe() {
        let clock = FakeClock::default();
        let mut device = FakeContender::new(&clock, 1, 1);
        measure(&mut device, &clock).unwrap();
        assert_eq!(PROBE_CONTEXT, (device.warm_ups + device.chunks) * CHUNK_TOKENS + device.warm_ups + device.steps);
    }
}
