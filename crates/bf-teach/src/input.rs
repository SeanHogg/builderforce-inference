//! The ONE global input hook, cross-platform: `rdev` delivers the person's clicks and keys
//! on Windows, macOS and X11 alike, so every platform implementation shares this module.
//!
//! `rdev` allows a process one `listen` loop, and it never returns, so it is started once
//! and fans events out to whoever is subscribed — the recorder (what the person does) and
//! replay (the Esc takeover). Only events that matter leave this module: left clicks with
//! their position and key presses with the modifier state. Mouse movement is kept here,
//! as the position of the next click, and never forwarded.

use crate::platform::{KeyName, Observed};
use rdev::{Button, EventType, Key};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

#[derive(Debug, Clone)]
pub enum Input {
    Click { x: i32, y: i32 },
    Key { key: Key, text: Option<String>, ctrl: bool, alt: bool, shift: bool, meta: bool },
}

/// Backlog of observed input, drained by `next` with a timeout.
static QUEUE: Mutex<VecDeque<Input>> = Mutex::new(VecDeque::new());
static WAKE: Condvar = Condvar::new();
static STARTED: OnceLock<()> = OnceLock::new();
/// Set while replay is injecting input, so the hook does not report the skill's own
/// keystrokes as the person's (an injected Esc must not stop the run).
static INJECTING: AtomicBool = AtomicBool::new(false);

/// Ensure the listen loop is running and the hook is allowed to observe input.
pub fn subscribe() {
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("bf-input-hook".into()).spawn(listen);
    });
}

/// The next observed input, waiting up to `timeout`. `None` on timeout.
pub fn next(timeout: Duration) -> Result<Input, std::sync::mpsc::RecvTimeoutError> {
    let deadline = std::time::Instant::now() + timeout;
    let mut q = QUEUE.lock().unwrap();
    loop {
        if let Some(ev) = q.pop_front() {
            return Ok(ev);
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return Err(std::sync::mpsc::RecvTimeoutError::Timeout);
        }
        let (guard, _) = WAKE.wait_timeout(q, deadline - now).unwrap();
        q = guard;
    }
}

/// The next observed input as the platform-neutral [`Observed`] every platform's
/// `Platform::poll` returns; `None` on timeout.
pub fn poll(timeout: Duration) -> Option<Observed> {
    match next(timeout).ok()? {
        Input::Click { x, y } => Some(Observed::Click { x, y }),
        Input::Key { key, text, ctrl, alt, shift, meta } => Some(Observed::Key { key: map_key(key), text, ctrl, alt, shift, meta }),
    }
}

/// Run `f` with the hook ignoring input, for input replay generates itself.
pub fn injecting<T>(f: impl FnOnce() -> T) -> T {
    INJECTING.store(true, Ordering::SeqCst);
    let out = f();
    // Injected events are asynchronous: give the hook time to see (and drop) the last one.
    std::thread::sleep(Duration::from_millis(60));
    INJECTING.store(false, Ordering::SeqCst);
    out
}

/// The platform-neutral name of an `rdev` key — the one mapping every platform's
/// recorder uses (rdev's key set is the same on Windows and macOS).
pub fn map_key(key: Key) -> KeyName {
    match key {
        Key::Return | Key::KpReturn => KeyName::Return,
        Key::Tab => KeyName::Tab,
        Key::Escape => KeyName::Escape,
        Key::Delete => KeyName::Delete,
        Key::Backspace => KeyName::Backspace,
        Key::UpArrow => KeyName::Up,
        Key::DownArrow => KeyName::Down,
        Key::LeftArrow => KeyName::Left,
        Key::RightArrow => KeyName::Right,
        Key::PageUp => KeyName::PageUp,
        Key::PageDown => KeyName::PageDown,
        Key::Home => KeyName::Home,
        Key::End => KeyName::End,
        Key::Space => KeyName::Space,
        other => {
            let dbg = format!("{other:?}");
            if let Some(letter) = dbg.strip_prefix("Key").filter(|l| l.len() == 1) {
                KeyName::Char(letter.chars().next().unwrap().to_ascii_lowercase())
            } else if let Some(digit) = dbg.strip_prefix("Num").filter(|d| d.len() == 1) {
                KeyName::Char(digit.chars().next().unwrap())
            } else if dbg.starts_with('F') && dbg[1..].parse::<u8>().is_ok() {
                KeyName::Function(dbg[1..].parse().unwrap())
            } else {
                KeyName::Other
            }
        }
    }
}

/// A modifier in a recorded shortcut. `Win` is the label [`crate::engine::key_label`] gives
/// the Windows logo key and the macOS Command key alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modifier {
    Ctrl,
    Alt,
    Shift,
    Win,
}

/// `Ctrl+Shift+S` → ([Ctrl, Shift], Char('s')): the one parser for the shortcuts recording
/// writes ([`crate::engine::key_label`]), so every platform replays the same label set and
/// maps only the result to its own key codes. `None` for a label it does not know.
pub fn parse_combo(combo: &str) -> Option<(Vec<Modifier>, KeyName)> {
    let mut parts: Vec<&str> = combo.split('+').collect();
    let last = parts.pop()?;
    let mods = parts
        .into_iter()
        .map(|m| match m {
            "Ctrl" => Some(Modifier::Ctrl),
            "Alt" => Some(Modifier::Alt),
            "Shift" => Some(Modifier::Shift),
            "Win" => Some(Modifier::Win),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let key = match last {
        "Enter" => KeyName::Return,
        "Tab" => KeyName::Tab,
        "Escape" => KeyName::Escape,
        "Delete" => KeyName::Delete,
        "Up" => KeyName::Up,
        "Down" => KeyName::Down,
        "Left" => KeyName::Left,
        "Right" => KeyName::Right,
        "PageUp" => KeyName::PageUp,
        "PageDown" => KeyName::PageDown,
        "Home" => KeyName::Home,
        "End" => KeyName::End,
        "Space" => KeyName::Space,
        f if f.starts_with('F') && f.len() > 1 => match f[1..].parse::<u8>().ok()? {
            n @ 1..=12 => KeyName::Function(n),
            _ => return None,
        },
        c if c.chars().count() == 1 => KeyName::Char(c.chars().next()?.to_ascii_lowercase()),
        _ => return None,
    };
    Some((mods, key))
}

fn publish(input: Input) {
    QUEUE.lock().unwrap().push_back(input);
    WAKE.notify_one();
}

fn listen() {
    let (mut x, mut y) = (0.0f64, 0.0f64);
    let (mut ctrl, mut alt, mut shift, mut meta) = (false, false, false, false);
    let result = rdev::listen(move |event| {
        match event.event_type {
            EventType::MouseMove { x: mx, y: my } => {
                x = mx;
                y = my;
            }
            EventType::KeyPress(k) | EventType::KeyRelease(k) => {
                let down = matches!(event.event_type, EventType::KeyPress(_));
                match k {
                    Key::ControlLeft | Key::ControlRight => ctrl = down,
                    Key::Alt | Key::AltGr => alt = down,
                    Key::ShiftLeft | Key::ShiftRight => shift = down,
                    Key::MetaLeft | Key::MetaRight => meta = down,
                    _ if down && !INJECTING.load(Ordering::SeqCst) => {
                        publish(Input::Key { key: k, text: event.name.clone(), ctrl, alt, shift, meta });
                    }
                    _ => {}
                }
            }
            EventType::ButtonPress(Button::Left) if !INJECTING.load(Ordering::SeqCst) => {
                publish(Input::Click { x: x.round() as i32, y: y.round() as i32 });
            }
            _ => {}
        }
    });
    if let Err(e) = result {
        eprintln!("bf-teach: input hook failed: {e:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_map_key_is_the_one_mapping_windows_and_macos_record_with() {
        assert_eq!(map_key(Key::Return), KeyName::Return);
        assert_eq!(map_key(Key::KpReturn), KeyName::Return);
        assert_eq!(map_key(Key::Escape), KeyName::Escape);
        assert_eq!(map_key(Key::PageDown), KeyName::PageDown);
        assert_eq!(map_key(Key::Space), KeyName::Space);
        assert_eq!(map_key(Key::KeyA), KeyName::Char('a'));
        assert_eq!(map_key(Key::Num7), KeyName::Char('7'));
        assert_eq!(map_key(Key::F5), KeyName::Function(5));
        assert_eq!(map_key(Key::F12), KeyName::Function(12));
        assert_eq!(map_key(Key::CapsLock), KeyName::Other);
    }

    #[test]
    fn regression_parse_combo_reads_every_label_key_label_writes() {
        use crate::engine::key_label;
        assert_eq!(parse_combo("Enter"), Some((vec![], KeyName::Return)));
        assert_eq!(parse_combo("Ctrl+S"), Some((vec![Modifier::Ctrl], KeyName::Char('s'))));
        assert_eq!(parse_combo("Alt+F4"), Some((vec![Modifier::Alt], KeyName::Function(4))));
        assert_eq!(
            parse_combo("Ctrl+Shift+Win+PageDown"),
            Some((vec![Modifier::Ctrl, Modifier::Shift, Modifier::Win], KeyName::PageDown))
        );
        // Round trip: what recording labels, replay parses back to the same key.
        for (key, ctrl, alt, shift, meta) in [
            (KeyName::Char('q'), false, false, false, true),
            (KeyName::Function(12), true, false, true, false),
            (KeyName::Delete, false, false, false, false),
            (KeyName::Char('7'), true, false, false, false),
        ] {
            let label = key_label(key, ctrl, alt, shift, meta).unwrap();
            let (mods, parsed) = parse_combo(&label).unwrap();
            assert_eq!(parsed, key, "{label}");
            assert_eq!(mods.contains(&Modifier::Win), meta, "{label}");
        }
    }

    #[test]
    fn regression_injecting_suppresses_the_hook_only_while_it_runs() {
        assert!(!INJECTING.load(Ordering::SeqCst));
        let inside = injecting(|| INJECTING.load(Ordering::SeqCst));
        assert!(inside, "the hook must ignore input while replay injects it");
        assert!(!INJECTING.load(Ordering::SeqCst));
        // The closure's result passes through unchanged.
        assert_eq!(injecting(|| 7), 7);
    }

    #[test]
    fn regression_parse_combo_rejects_unknown_labels() {
        assert_eq!(parse_combo("Meta+A"), None);
        assert_eq!(parse_combo("F13"), None);
        assert_eq!(parse_combo("F0"), None);
        assert_eq!(parse_combo("Backspace"), None);
        assert_eq!(parse_combo(""), None);
    }
}
