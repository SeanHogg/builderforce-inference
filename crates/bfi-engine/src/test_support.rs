//! Test helpers shared by the engine's unit tests.

use std::future::Future;
use std::task::{Context, Poll, Waker};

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
