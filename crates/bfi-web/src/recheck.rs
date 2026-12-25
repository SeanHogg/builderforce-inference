//! Polling a load, a turn or the opening of the GPU again although nothing woke it.
//!
//! A lost GPU wakes whoever waits for it, but a browser may never report the loss.
//! bfi-core ends such a wait after a time limit, which only a poll can notice, and here
//! nothing polls a promise that is not woken.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsValue;

use crate::js::call;

/// `None`: this build has no GPU to wait for.
#[cfg(feature = "webgpu")]
const EVERY: Option<Duration> = Some(bfi_core::resident::RECHECK);
#[cfg(not(feature = "webgpu"))]
const EVERY: Option<Duration> = None;

/// `task`, polled at least once every [`EVERY`] until it is done or dropped.
pub struct Rechecked<F> {
    task: Pin<Box<F>>,
    waker: Rc<RefCell<Option<Waker>>>,
    _timer: Option<Interval>,
}

impl<F: Future> Rechecked<F> {
    pub fn new(task: F) -> Self {
        let waker = Rc::new(RefCell::new(None::<Waker>));
        let last = waker.clone();
        let timer = EVERY.and_then(|every| {
            Interval::start(every, move || {
                if let Some(waker) = &*last.borrow() {
                    waker.wake_by_ref();
                }
            })
        });
        Self { task: Box::pin(task), waker, _timer: timer }
    }
}

impl<F: Future> Future for Rechecked<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        *self.waker.borrow_mut() = Some(cx.waker().clone());
        self.task.as_mut().poll(cx)
    }
}

/// `open`, which waits for the browser to answer about the GPU, or why not once that took
/// too long: a browser may never answer. What it opens after that is dropped, and a device
/// is given back by its drop.
pub async fn opened<T>(open: impl Future<Output = T> + 'static) -> Result<T, String> {
    #[cfg(feature = "webgpu")]
    {
        let mut wait = bfi_core::resident::WithinOpenLimit::new(open);
        let answer = Rechecked::new(&mut wait).await;
        if answer.is_err() {
            wasm_bindgen_futures::spawn_local(async move { drop(wait.late().await) });
        }
        answer
    }
    #[cfg(not(feature = "webgpu"))]
    Ok(open.await)
}

/// `setInterval`, cleared on drop.
struct Interval {
    id: JsValue,
    _tick: Closure<dyn FnMut()>,
}

impl Interval {
    /// `None` in a realm without timers.
    fn start(every: Duration, tick: impl FnMut() + 'static) -> Option<Self> {
        let tick = Closure::<dyn FnMut()>::new(tick);
        let args = [tick.as_ref().clone(), JsValue::from_f64(every.as_millis() as f64)];
        let id = call(&js_sys::global(), "setInterval", &args).ok()?;
        Some(Self { id, _tick: tick })
    }
}

impl Drop for Interval {
    fn drop(&mut self) {
        let _ = call(&js_sys::global(), "clearInterval", std::slice::from_ref(&self.id));
    }
}
