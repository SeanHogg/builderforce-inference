//! macOS: the [`Platform`] implementation built on the Accessibility API (element
//! identity, [`ax`]) and `CGEvent` (input injection, [`keys`] plans it and [`inject`] posts it). Input observation is the
//! shared [`crate::input`] hook (`rdev` supports macOS natively) and screenshots are the
//! shared [`crate::shot`] (`xcap` supports macOS natively).
//!
//! Everything here needs Accessibility permission ("System Settings → Privacy & Security →
//! Accessibility" for Synapse). The first API call returns a clear error until the person
//! grants it.

mod ax;
mod inject;
mod keys;
pub(crate) mod layout;
pub(crate) mod main_loop;

use crate::input;
use crate::platform::{Element, Observed, Platform, Window};
use crate::{procs, shot};
use accessibility::{AXUIElement, AXUIElementActions};
use anyhow::Result;
use std::any::Any;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How often a lookup error is repeated on stderr: recording looks up an element per click,
/// and a missing permission fails every one of them the same way.
const REPORT_EVERY_SECS: u64 = 30;
static LAST_REPORT: AtomicU64 = AtomicU64::new(0);

/// Whether an error at `now` (epoch seconds) is reported, given the last report time; claims
/// the slot when it is.
fn due(last: &AtomicU64, now: u64) -> bool {
    let prev = last.load(Ordering::Relaxed);
    (prev == 0 || now.saturating_sub(prev) >= REPORT_EVERY_SECS)
        && last.compare_exchange(prev, now.max(1), Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

/// An element lookup for a [`Platform`] method that can only answer "none": a real error
/// (above all a missing Accessibility permission) is reported on stderr, the helper's log —
/// at most once per [`REPORT_EVERY_SECS`] — instead of passing for "no element there".
fn reported(lookup: Result<Option<AXUIElement>>) -> Option<AXUIElement> {
    lookup.unwrap_or_else(|e| {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(1);
        if due(&LAST_REPORT, now) {
            eprintln!("bf-teach: {e:#}");
        }
        None
    })
}

pub struct MacPlatform;

impl MacPlatform {
    pub fn new() -> Self {
        Self
    }
}

impl Platform for MacPlatform {
    fn name(&self) -> &'static str {
        "macos"
    }

    fn subscribe(&mut self) -> Result<()> {
        ax::ensure_trusted()?;
        input::subscribe();
        Ok(())
    }

    fn poll(&mut self, timeout: Duration) -> Option<Observed> {
        input::poll(timeout)
    }

    fn element_at(&mut self, x: i32, y: i32) -> Option<Box<dyn Element>> {
        reported(ax::element_at(x, y)).map(|el| Box::new(MacEl(el)) as Box<dyn Element>)
    }

    fn focused_element(&mut self) -> Option<Box<dyn Element>> {
        reported(ax::focused()).map(|el| Box::new(MacEl(el)) as Box<dyn Element>)
    }

    fn describe_element(&mut self, element: &dyn Element, click: Option<(i32, i32)>, process_name: &str) -> crate::model::ElementRef {
        let Some(el) = element.as_any().downcast_ref::<MacEl>() else { return crate::model::ElementRef::default() };
        let (win_origin, win_title) = ax::window_of(&el.0).unwrap_or(((0, 0), String::new()));
        let win_pid = ax::pid(&el.0).and_then(procs::name_of);
        let (px, py) = click.unwrap_or_else(|| ax::centre(&el.0));
        crate::model::ElementRef {
            name: ax::title(&el.0),
            automation_id: ax::identifier(&el.0),
            control_type: ax::role(&el.0),
            class_name: String::new(),
            window_title: win_title,
            process_name: if process_name.is_empty() { win_pid.unwrap_or_default() } else { process_name.to_string() },
            rel_x: px - win_origin.0,
            rel_y: py - win_origin.1,
        }
    }

    fn same_element(&mut self, a: &dyn Element, b: &dyn Element) -> bool {
        let (Some(a), Some(b)) = (a.as_any().downcast_ref::<MacEl>(), b.as_any().downcast_ref::<MacEl>()) else { return false };
        // AXUIElement equality is CFEqual, which is true for the same underlying element.
        a.0 == b.0
    }

    fn windows_of(&mut self, pids: &[u32]) -> Vec<Box<dyn Window>> {
        pids.iter()
            .flat_map(|&pid| ax::windows_of(pid))
            .map(|(el, title, origin)| Box::new(MacWindow { el, title, origin }) as Box<dyn Window>)
            .collect()
    }

    fn find(&mut self, window: &dyn Window, target: &crate::model::ElementRef) -> Option<Box<dyn Element>> {
        let win = window.as_any().downcast_ref::<MacWindow>()?;
        ax::find_in(&win.el, target).map(|el| Box::new(MacEl(el)) as Box<dyn Element>)
    }

    fn injecting(&mut self, f: &mut dyn FnMut()) {
        input::injecting(f)
    }

    fn click_at(&mut self, x: i32, y: i32) -> Result<()> {
        inject::click_at(x, y)
    }

    fn replace_text(&mut self, text: &str) -> Result<()> {
        // Select the focused field's contents through Accessibility when it allows it (no
        // keystroke, so no layout); otherwise Cmd+A. Then Backspace clears it and the text
        // is typed.
        let selected = reported(ax::focused()).is_some_and(|el| ax::select_all(&el));
        let steps = inject::replace_text(text, !selected)?;
        let mut out = Ok(());
        self.injecting(&mut || out = inject::post_all(&steps));
        out
    }

    fn send_keys(&mut self, combo: &str) -> Result<()> {
        let steps = inject::combo(combo)?;
        let mut out = Ok(());
        self.injecting(&mut || out = inject::post_all(&steps));
        out
    }

    fn capture(&mut self, x: i32, y: i32, dir: &Path, name: &str) -> Result<String> {
        shot::capture(x, y, dir, name)
    }
}

pub(crate) struct MacEl(AXUIElement);

impl Element for MacEl {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn is_password(&self) -> bool {
        // macOS exposes password fields as secure text fields; the subrole is the signal.
        ax::subrole(&self.0).as_deref() == Some("AXSecureTextField")
    }
    fn value(&self) -> Option<String> {
        ax::value(&self.0)
    }
    fn centre(&self) -> (i32, i32) {
        ax::centre(&self.0)
    }
    fn pid(&self) -> Option<u32> {
        ax::pid(&self.0)
    }
    fn invoke(&self) -> bool {
        // AXPress is how a button/menu is activated without a pointer.
        self.0.press().is_ok()
    }
    fn click(&self) -> bool {
        let (x, y) = ax::centre(&self.0);
        inject::click_at(x, y).is_ok()
    }
    fn set_value(&self, value: &str) -> bool {
        ax::set_value(&self.0, value)
    }
    fn focus(&self) -> bool {
        ax::set_focused(&self.0)
    }
}

struct MacWindow {
    el: AXUIElement,
    title: String,
    origin: (i32, i32),
}

impl Window for MacWindow {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn title(&self) -> &str {
        &self.title
    }
    fn origin(&self) -> (i32, i32) {
        self.origin
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_lookup_errors_are_reported_at_most_every_30_seconds() {
        let last = AtomicU64::new(0);
        assert!(due(&last, 1000), "the first error is reported");
        assert!(!due(&last, 1001));
        assert!(!due(&last, 1029));
        assert!(due(&last, 1030));
        assert!(!due(&last, 1031));
    }
}
