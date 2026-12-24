//! Posting input through `CGEvent`: the [`keys::Step`] plans and clicks. One event source
//! per chord, text run or click, shared by every event in it.

use super::keys::{self, Step};
use super::layout::Layout;
use crate::input;
use anyhow::{anyhow, Result};
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation, CGEventType, CGMouseButton};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use core_graphics::geometry::CGPoint;

fn source() -> Result<CGEventSource> {
    CGEventSource::new(CGEventSourceStateID::CombinedSessionState).map_err(|_| anyhow!("no CGEventSource"))
}

fn post(src: &CGEventSource, step: &Step) -> Result<()> {
    let (code, down, flags, text) = match *step {
        Step::Key { code, down, flags } => (code, down, flags, None),
        // Keycode 0 carries the text; the Unicode string is what a text field inserts.
        Step::Text { ch, down } => (0, down, 0, Some(ch)),
    };
    let ev = CGEvent::new_keyboard_event(src.clone(), code, down).map_err(|_| anyhow!("could not create a key event"))?;
    ev.set_flags(CGEventFlags::from_bits_truncate(flags));
    if let Some(ch) = text {
        ev.set_string(&ch.to_string());
    }
    ev.post(CGEventTapLocation::AnnotatedSession);
    Ok(())
}

/// Post a plan with one event source; a failure releases what is held (see [`keys::run_steps`]).
pub(super) fn post_all(steps: &[Step]) -> Result<()> {
    let src = source()?;
    keys::run_steps(steps, |s| post(&src, s))
}

/// A recorded shortcut, mapped through the current keyboard layout.
pub(super) fn combo(combo: &str) -> Result<Vec<Step>> {
    let layout = Layout::current();
    keys::combo_steps(combo, |c| layout.code(c)).ok_or_else(|| anyhow!("unknown key “{combo}”"))
}

/// replace_text's plan. The layout is looked up only for the Cmd+A fallback — typed text and
/// Backspace need none.
pub(super) fn replace_text(text: &str, select_all_by_key: bool) -> Result<Vec<Step>> {
    let steps = if select_all_by_key {
        let layout = Layout::current();
        keys::replace_text_steps(text, true, |c| layout.code(c))
    } else {
        keys::replace_text_steps(text, false, |_| None)
    };
    steps.ok_or_else(|| anyhow!("this keyboard layout has no key for Cmd+A"))
}

/// A left click at a screen point, while the input hook ignores injected input.
pub(super) fn click_at(x: i32, y: i32) -> Result<()> {
    input::injecting(|| {
        let src = source()?;
        let point = CGPoint::new(f64::from(x), f64::from(y));
        for t in [CGEventType::LeftMouseDown, CGEventType::LeftMouseUp] {
            let ev = CGEvent::new_mouse_event(src.clone(), t, point, CGMouseButton::Left)
                .map_err(|_| anyhow!("could not create a mouse event"))?;
            ev.post(CGEventTapLocation::AnnotatedSession);
        }
        Ok(())
    })
}
