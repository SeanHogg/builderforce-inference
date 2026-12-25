//! A limit on waiting for a browser to open the GPU. Natively a thread and `opening.rs`
//! do that; here the wait is a future, and the limit is only seen when it is polled.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use cubecl::profile::Instant;

use super::waited::Waited;
use super::RECHECK;

/// How long a browser may take to answer: the adapter request and the device together. A
/// JUDGEMENT, like the native limits. It is a little under five [`RECHECK`]s, so that the
/// fifth look ends the wait and the engine answers before a host's own 30 s do.
const OPEN_LIMIT: Duration = Duration::from_secs(24);

/// `open`, or why not once it was waited for too long. Whoever drives this polls it at least
/// once every [`RECHECK`]. Nothing remembers the refusal, so a later attempt may succeed.
pub struct WithinOpenLimit<F> {
    open: Pin<Box<F>>,
    waited: Waited,
    clock: fn() -> Instant,
}

impl<F: Future> WithinOpenLimit<F> {
    pub fn new(open: F) -> Self {
        Self::on(Instant::now, open)
    }

    /// What was given up on, still opening: whoever started it must see it through, to give
    /// back what it opens.
    pub fn late(self) -> Pin<Box<F>> {
        self.open
    }

    fn on(clock: fn() -> Instant, open: F) -> Self {
        Self { open: Box::pin(open), waited: Waited::new(RECHECK, clock()), clock }
    }
}

impl<F: Future> Future for WithinOpenLimit<F> {
    type Output = Result<F::Output, String>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // First: what did open is kept, however late it is.
        if let Poll::Ready(opened) = self.open.as_mut().poll(cx) {
            return Poll::Ready(Ok(opened));
        }
        let now = (self.clock)();
        if self.waited.look(now) < OPEN_LIMIT {
            return Poll::Pending;
        }
        Poll::Ready(Err(format!("the GPU did not open within its limit of {} s", OPEN_LIMIT.as_secs())))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::future::poll_fn;
    use std::sync::LazyLock;
    use std::task::Waker;

    use super::*;

    thread_local! {
        static AHEAD: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    }

    fn clock() -> Instant {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        *START + AHEAD.get()
    }

    /// What a poll says `after` the last one.
    fn poll<F: Future>(wait: &mut WithinOpenLimit<F>, after: Duration) -> Poll<Result<F::Output, String>> {
        AHEAD.set(AHEAD.get() + after);
        Pin::new(wait).poll(&mut Context::from_waker(Waker::noop()))
    }

    #[test]
    fn regression_a_browser_that_never_answers_ends_at_the_fifth_look_within_the_hosts_30_seconds() {
        let mut wait = WithinOpenLimit::on(clock, std::future::pending::<()>());
        for look in 1..5 {
            assert!(poll(&mut wait, RECHECK).is_pending(), "look {look}");
        }
        assert_eq!(poll(&mut wait, RECHECK), Poll::Ready(Err("the GPU did not open within its limit of 24 s".into())));
        assert!(5 * RECHECK < Duration::from_secs(30));
    }

    #[test]
    fn what_opens_after_the_refusal_can_still_be_seen_through() {
        let open = Cell::new(false);
        let mut wait = WithinOpenLimit::on(clock, poll_fn(|_| if open.get() { Poll::Ready(7) } else { Poll::Pending }));
        while poll(&mut wait, RECHECK).is_pending() {}
        open.set(true);
        assert_eq!(wait.late().as_mut().poll(&mut Context::from_waker(Waker::noop())), Poll::Ready(7));
    }

    #[test]
    fn a_laptop_that_sleeps_while_the_gpu_opens_keeps_it() {
        let mut opened = false;
        let mut wait = WithinOpenLimit::on(clock, poll_fn(|_| if std::mem::replace(&mut opened, true) { Poll::Ready(7) } else { Poll::Pending }));
        assert!(poll(&mut wait, Duration::from_secs(8 * 3600)).is_pending());
        assert_eq!(poll(&mut wait, RECHECK), Poll::Ready(Ok(7)));
    }

    #[test]
    fn what_opened_late_is_kept_when_nobody_was_told_it_failed() {
        let mut polls = 0;
        let mut wait = WithinOpenLimit::on(
            clock,
            poll_fn(|_| {
                polls += 1;
                if polls < 5 { Poll::Pending } else { Poll::Ready(7) }
            }),
        );
        for _ in 1..5 {
            assert!(poll(&mut wait, RECHECK).is_pending());
        }
        assert_eq!(poll(&mut wait, RECHECK), Poll::Ready(Ok(7)));
    }
}
