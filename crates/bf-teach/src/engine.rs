//! Recording and replay, written once against [`crate::platform::Platform`].
//!
//! A click becomes "clicked <element>". Typing becomes one "set <field> to <value>" when
//! the person moves on — the value read back from the field itself, so a typo and its
//! correction record as the final text. Enter, Tab, arrows and shortcuts are steps of
//! their own. Password fields record that they were filled, never what with. Input to any
//! other program, including Synapse itself, is ignored.
//!
//! Replay finds each element by accessibility identity (retrying while the UI catches up),
//! acts through the platform and verifies, or — when the element cannot be found — acts at
//! its recorded position inside the window and says so in the audit trail. Steps marked for
//! approval wait for the person. Esc, or Stop in the window, ends the run at once.

use crate::model::{new_id, Action, ElementRef, RecordedStep};
use crate::platform::{KeyName, Observed, Platform};
use crate::procs::Scope;
use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(250);

// --------------------------------------------------------------- recording

pub struct Recording {
    stop: Arc<AtomicBool>,
    steps: Arc<Mutex<Vec<RecordedStep>>>,
    error: Arc<Mutex<Option<String>>>,
    handle: Option<JoinHandle<()>>,
}

impl Recording {
    /// The steps so far (the window shows them live).
    pub fn steps(&self) -> Vec<RecordedStep> {
        self.steps.lock().unwrap().clone()
    }

    /// How many steps so far, without copying them.
    pub fn step_count(&self) -> usize {
        self.steps.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Why recording ended early, if it did (the program could not start, for one).
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    pub fn is_running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Stop and return every step, with any half-typed value flushed.
    pub fn stop(mut self) -> Vec<RecordedStep> {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.steps()
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

/// Launch `program` and start recording it. Screenshots go into `shots_dir`.
pub fn start_recording(program: &str, args: &[String], shots_dir: &Path) -> Result<Recording> {
    if !Path::new(program).exists() {
        return Err(anyhow!("{program} was not found"));
    }
    let child = std::process::Command::new(program)
        .args(args)
        .spawn()
        .map_err(|e| anyhow!("could not start {program}: {e}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let steps = Arc::new(Mutex::new(Vec::new()));
    let error = Arc::new(Mutex::new(None));
    let ctx = Ctx {
        program: program.to_string(),
        root_pid: child.id(),
        shots: shots_dir.to_path_buf(),
        steps: steps.clone(),
    };
    let (stop_t, error_t) = (stop.clone(), error.clone());
    let handle = std::thread::Builder::new().name("bf-teach-record".into()).spawn(move || {
        if let Err(e) = record_loop(ctx, &stop_t) {
            *error_t.lock().unwrap() = Some(format!("{e:#}"));
        }
    })?;
    Ok(Recording { stop, steps, error, handle: Some(handle) })
}

struct Ctx {
    program: String,
    root_pid: u32,
    shots: PathBuf,
    steps: Arc<Mutex<Vec<RecordedStep>>>,
}

/// A field being typed into, flushed as one SetValue when the person moves on.
struct Typing {
    element: Box<dyn crate::platform::Element>,
    target: ElementRef,
    buffer: String,
    secret: bool,
    at: (i32, i32),
}

fn record_loop(ctx: Ctx, stop: &AtomicBool) -> Result<()> {
    let mut platform = crate::platform::select();
    platform.subscribe()?;
    let mut scope = Scope::new(ctx.root_pid, &ctx.program);
    let started = Instant::now();
    let mut typing: Option<Typing> = None;
    let mut push = |action: Action, at: (i32, i32), platform: &mut dyn Platform| {
        let id = new_id();
        let screenshot = platform.capture(at.0, at.1, &ctx.shots, &id).ok();
        ctx.steps.lock().unwrap().push(RecordedStep {
            id,
            at_ms: started.elapsed().as_millis() as u64,
            action,
            screenshot,
        });
    };

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Some(event) = platform.poll(POLL) else { continue };
        match event {
            Observed::Click { x, y } => {
                let Some(el) = platform.element_at(x, y) else { continue };
                let Some(pid) = el.pid().filter(|p| scope.contains(*p)) else { continue };
                if let Some(t) = typing.take() {
                    flush(t, &mut push, platform.as_mut());
                }
                let target = platform.describe_element(el.as_ref(), Some((x, y)), &scope.name(pid));
                push(Action::Click { target }, (x, y), platform.as_mut());
            }
            Observed::Key { key, text, ctrl, alt, shift, meta } => {
                let Some(el) = platform.focused_element() else { continue };
                let Some(pid) = el.pid().filter(|p| scope.contains(*p)) else { continue };
                // Focus moved to another field: the previous one is done.
                let moved = typing
                    .as_ref()
                    .is_some_and(|t| !platform.same_element(t.element.as_ref(), el.as_ref()));
                if moved {
                    flush(typing.take().expect("checked"), &mut push, platform.as_mut());
                }
                let secret = el.is_password();
                let printable = text.as_deref().filter(|s| !s.is_empty() && s.chars().all(|c| !c.is_control()));
                if let (Some(s), false, false, false) = (printable, ctrl, alt, meta) {
                    let t = typing.get_or_insert_with(|| {
                        let at = el.centre();
                        let target = platform.describe_element(el.as_ref(), None, &scope.name(pid));
                        Typing { target, element: el, buffer: String::new(), secret, at }
                    });
                    // A password's characters never reach memory, let alone disk.
                    if !t.secret {
                        t.buffer.push_str(s);
                    }
                    continue;
                }
                if key == KeyName::Backspace {
                    if let Some(t) = typing.as_mut() {
                        t.buffer.pop();
                    }
                    continue;
                }
                let Some(label) = key_label(key, ctrl, alt, shift, meta) else { continue };
                if let Some(t) = typing.take() {
                    flush(t, &mut push, platform.as_mut());
                }
                let at = el.centre();
                let target = platform.describe_element(el.as_ref(), None, &scope.name(pid));
                push(Action::Keys { keys: label, target: Some(target) }, at, platform.as_mut());
            }
        }
    }
    if let Some(t) = typing.take() {
        flush(t, &mut push, platform.as_mut());
    }
    Ok(())
}

fn flush(t: Typing, push: &mut impl FnMut(Action, (i32, i32), &mut dyn Platform), platform: &mut dyn Platform) {
    let value = if t.secret {
        String::new()
    } else {
        // The field's own value is the truth (autocomplete, a corrected typo, a mask);
        // what was typed is the fallback for fields that expose none.
        t.element.value().filter(|v| !v.is_empty()).unwrap_or(t.buffer)
    };
    push(Action::SetValue { target: t.target, value, secret: t.secret }, t.at, platform);
}

/// `Enter`, `Ctrl+S`, `Alt+F4` — the keys that are actions rather than text. None for a
/// key that is neither (a lone modifier, a key with no name).
pub fn key_label(key: KeyName, ctrl: bool, alt: bool, shift: bool, meta: bool) -> Option<String> {
    let name = match key {
        KeyName::Return => "Enter".to_string(),
        KeyName::Tab => "Tab".into(),
        KeyName::Escape => "Escape".into(),
        KeyName::Delete => "Delete".into(),
        KeyName::Up => "Up".into(),
        KeyName::Down => "Down".into(),
        KeyName::Left => "Left".into(),
        KeyName::Right => "Right".into(),
        KeyName::PageUp => "PageUp".into(),
        KeyName::PageDown => "PageDown".into(),
        KeyName::Home => "Home".into(),
        KeyName::End => "End".into(),
        KeyName::Space => "Space".into(),
        KeyName::Char(c) if c.is_ascii_digit() => c.to_string(),
        KeyName::Char(c) if c.is_ascii_alphabetic() => c.to_ascii_uppercase().to_string(),
        KeyName::Function(n) => format!("F{n}"),
        _ => return None,
    };
    let is_plain_char = name.chars().count() == 1 || name == "Space";
    // A plain letter without a shortcut modifier is typing, handled as text.
    if is_plain_char && !ctrl && !alt && !meta {
        return None;
    }
    let mut parts = Vec::new();
    if ctrl {
        parts.push("Ctrl");
    }
    if alt {
        parts.push("Alt");
    }
    if shift {
        parts.push("Shift");
    }
    if meta {
        parts.push("Win");
    }
    parts.push(&name);
    Some(parts.join("+"))
}

mod replay;
pub use replay::{resolve_params, run_skill};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_labels_are_platform_neutral() {
        assert_eq!(key_label(KeyName::Char('s'), true, false, false, false).as_deref(), Some("Ctrl+S"));
        assert_eq!(key_label(KeyName::Function(4), false, true, false, false).as_deref(), Some("Alt+F4"));
        assert_eq!(key_label(KeyName::Return, false, false, false, false).as_deref(), Some("Enter"));
        // A plain letter is typing, not a step of its own.
        assert_eq!(key_label(KeyName::Char('a'), false, false, false, false), None);
        assert_eq!(key_label(KeyName::Backspace, false, false, false, false), None);
        // The Windows logo key and the macOS Command key share one label.
        assert_eq!(key_label(KeyName::Char('q'), false, false, false, true).as_deref(), Some("Win+Q"));
    }
}
