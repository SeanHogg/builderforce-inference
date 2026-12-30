//! One CubeCL stream for all the work of a model, whichever threads call it.
//!
//! CubeCL keeps a memory pool per calling thread (`memory.rs`). A server that answers each
//! request on another thread of a pool would reserve a forward's working buffers again on
//! every one of them.

use cubecl::stream_id::StreamId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane(StreamId);

impl Lane {
    /// The calling thread's.
    pub fn here() -> Self {
        Self(StreamId::current())
    }

    /// Run `f` as if on the thread this lane came from. A future must be driven to its end
    /// inside `f` (`block_on`), or its later polls are on the caller's own stream.
    pub fn run<T>(self, f: impl FnOnce() -> T) -> T {
        self.0.executes(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_another_thread_works_on_the_lane_and_then_on_its_own() {
        let lane = Lane::here();
        let (own, inside, after) = std::thread::spawn(move || (Lane::here(), lane.run(Lane::here), Lane::here())).join().unwrap();
        assert_eq!(inside, lane);
        assert!(own != lane && after == own);
    }
}
