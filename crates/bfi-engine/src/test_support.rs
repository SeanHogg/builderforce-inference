//! Test helpers shared by the engine's unit tests.

/// The toy with experts of `bfi-runtime`'s tests.
#[allow(dead_code)]
#[path = "../../bfi-runtime/src/fit/header_fixture.rs"]
pub(crate) mod header_fixture;

use std::future::Future;
use std::task::{Context, Poll, Waker};

use crate::host::Host;

/// A host without a clock or an event loop.
pub(crate) struct TestHost;
impl Host for TestHost {
    fn now_secs(&self) -> u64 {
        0
    }
    async fn yield_now(&self) {}
}

/// Drive a future that never pends for long (toy models, in-memory sources) to its end.
pub(crate) fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}
