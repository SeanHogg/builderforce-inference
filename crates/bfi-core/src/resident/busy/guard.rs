//! Awaiting a CubeCL timestamp readback that a lost device would turn into a panic.
//!
//! cubecl-wgpu 0.10 `timings.rs` `expect`s its buffer to map, and mapping fails once the
//! device is lost, possibly before wgpu reports the loss. A scope measures nothing then,
//! whatever the panic was.

use cubecl::future::DynFut;

use crate::resident::health::DeviceHealth;
use crate::resident::wait::Watched;

/// `readback`, or `None` once the device is lost.
pub(super) fn guarded<T: 'static>(readback: DynFut<T>, health: DeviceHealth) -> DynFut<Option<T>> {
    Box::pin(async move { Watched::new(readback, health).await.ok() })
}

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll, Waker};

    use super::*;

    fn poll<T>(f: &mut DynFut<T>) -> Poll<T> {
        f.as_mut().poll(&mut Context::from_waker(Waker::noop()))
    }

    #[test]
    fn a_readback_passes_through_while_the_device_lives() {
        let mut f = guarded(Box::pin(std::future::ready(7)), DeviceHealth::default());
        assert_eq!(poll(&mut f), Poll::Ready(Some(7)));
    }

    #[test]
    fn regression_a_loss_during_the_wait_ends_it_without_polling_again() {
        let health = DeviceHealth::default();
        let mut polls = 0;
        let readback = std::future::poll_fn(move |_| {
            polls += 1;
            assert_eq!(polls, 1, "polled after the loss");
            Poll::<u32>::Pending
        });
        let mut f = guarded(Box::pin(readback), health.clone());
        assert_eq!(poll(&mut f), Poll::Pending);
        health.mark_lost("Unknown: test".into());
        assert_eq!(poll(&mut f), Poll::Ready(None));
    }

    #[test]
    fn regression_a_failed_mapping_is_none_not_a_panic() {
        // The mapping can fail before wgpu reports the loss: `is_lost` is still false.
        let readback = std::future::poll_fn(|_| -> Poll<u32> { panic!("Failed to map buffer") });
        let mut f = guarded(Box::pin(readback), DeviceHealth::default());
        assert_eq!(poll(&mut f), Poll::Ready(None));
    }
}
