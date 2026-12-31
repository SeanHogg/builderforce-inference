//! Ending a pass of a model with experts while it runs. Such a pass can be long: many tokens share
//! it, so that each expert is read once, or runs over several rows at once. Every layer asks for
//! its experts, and there the pass can be told to end, wherever they live.

use std::sync::{Arc, Mutex, PoisonError};

use super::store::{Expert, ExpertStore};

/// Says whether the running pass is to end. It is asked before each expert runs.
pub type StopCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// A pass that a [`StopCheck`] ended. The sequence has the tokens it had before that pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the pass was stopped")]
pub struct PassStopped;

/// The experts of a store, until a check says that the pass is to end.
pub(crate) struct StoppableExperts {
    experts: Arc<dyn ExpertStore>,
    check: Mutex<Option<StopCheck>>,
}

impl StoppableExperts {
    pub(crate) fn new(experts: Arc<dyn ExpertStore>) -> Self {
        Self { experts, check: Mutex::default() }
    }

    /// See [`crate::Model::stop_when`].
    pub(crate) fn stop_when(&self, check: Option<StopCheck>) {
        *self.check.lock().unwrap_or_else(PoisonError::into_inner) = check;
    }
}

impl ExpertStore for StoppableExperts {
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        self.experts.get(layer, experts)
    }

    fn each(&self, layer: usize, experts: &[u32], run: &mut dyn FnMut(Arc<Expert>) -> anyhow::Result<()>) -> anyhow::Result<()> {
        // Taken once, so that no expert waits for the lock.
        let check = self.check.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let go_on = || if check.as_ref().is_some_and(|stop| stop()) { Err(PassStopped) } else { Ok(()) };
        // Before any read is ordered for a pass that ends here.
        go_on()?;
        self.experts.each(layer, experts, &mut |expert| {
            go_on()?;
            run(expert)
        })
    }

    fn capacity(&self, layer: usize) -> usize {
        self.experts.capacity(layer)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use super::*;
    use crate::tutil::f32_tensor;

    /// As many experts as are asked for.
    struct Any;

    impl ExpertStore for Any {
        fn get(&self, _layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
            let one = || f32_tensor(vec![1, 1], vec![1.0]);
            Ok(experts.iter().map(|_| Arc::new(Expert { gate: one(), up: one(), down: one() })).collect())
        }

        fn capacity(&self, _layer: usize) -> usize {
            4
        }
    }

    #[test]
    fn a_check_is_asked_before_each_expert_until_it_is_cleared() {
        let experts = StoppableExperts::new(Arc::new(Any));
        // How many ran, and whether the pass was stopped.
        let run = || {
            let mut ran = 0;
            let ended = experts.each(0, &[0, 1, 2], &mut |_| {
                ran += 1;
                Ok(())
            });
            (ran, ended.is_err_and(|e| e.is::<PassStopped>()))
        };
        assert_eq!(run(), (3, false), "without a check");
        // Asked once before the experts are asked for, then before each.
        for (says_so_after, want) in [(0, (0, true)), (1, (0, true)), (3, (2, true)), (4, (3, false))] {
            let asked = AtomicUsize::new(0);
            experts.stop_when(Some(Arc::new(move || asked.fetch_add(1, SeqCst) >= says_so_after)));
            assert_eq!(run(), want, "after {says_so_after} answers");
        }
        experts.stop_when(Some(Arc::new(|| true)));
        assert_eq!(run(), (0, true));
        experts.stop_when(None);
        assert_eq!(run(), (3, false), "a check that is cleared stops nothing");
    }
}
