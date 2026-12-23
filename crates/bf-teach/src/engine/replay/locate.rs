//! Finding a step's window and element on replay, retrying while the UI settles.

use super::{Runner, Stop};
use crate::model::ElementRef;
use std::time::Duration;

/// What `locate` found: the target's window and element, each when found.
type Located = (Option<Box<dyn crate::platform::Window>>, Option<Box<dyn crate::platform::Element>>);

const ELEMENT_WAIT: Duration = Duration::from_secs(5);

impl Runner<'_> {
    /// The window a step was recorded in: same title, else one containing it, else the
    /// program's first window.
    fn window_for(&mut self, target: &ElementRef) -> Option<Box<dyn crate::platform::Window>> {
        let pids = self.scope.pids();
        let mut wins = self.platform.windows_of(&pids);
        let pick = wins
            .iter()
            .position(|w| w.title() == target.window_title)
            .or_else(|| wins.iter().position(|w| !target.window_title.is_empty() && w.title().contains(&target.window_title)))
            .or(if wins.is_empty() { None } else { Some(0) })?;
        Some(wins.swap_remove(pick))
    }

    /// Find the step's element, retrying while the UI settles. Returns the window too,
    /// for the positional fallback.
    pub(super) fn locate(
        &mut self,
        target: &ElementRef,
    ) -> std::result::Result<Located, Stop> {
        let mut found = (None, None);
        self.wait_for(ELEMENT_WAIT, |r| {
            let win = r.window_for(target);
            let el = win.as_ref().and_then(|w| r.platform.find(w.as_ref(), target));
            let done = el.is_some();
            found = (win, el);
            done
        })?;
        Ok(found)
    }
}
