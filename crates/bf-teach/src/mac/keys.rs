//! What a recorded key or shortcut becomes on macOS, as a pure plan of key events
//! ([`Step`]) that [`super::inject`] posts. The shortcut labels are parsed once by the shared
//! [`input::parse_combo`]; this module maps the result to macOS virtual key codes and
//! `CGEventFlags`, so every key event of a chord carries its modifier state (apps match a
//! shortcut on the keycode plus the flags, never on the text).
//!
//! Letters and digits go out as real keycodes. Which physical key types `s` depends on the
//! keyboard layout (on AZERTY keycode 0 is `q`), so the caller passes the current layout's
//! lookup ([`super::layout::Layout`]); the US-ANSI table is only the fallback.

use crate::input::{self, Modifier};
use crate::platform::KeyName;
use core_graphics::event::{CGKeyCode, KeyCode};

/// One key event to post.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// A virtual key going down or up, with the modifier flags held at that moment.
    Key { code: CGKeyCode, down: bool, flags: u64 },
    /// A character typed as text (a Unicode keyboard event, no modifiers): replace_text's
    /// typing, never a shortcut.
    Text { ch: char, down: bool },
}

/// `CGEventFlags` bits (IOLLEvent.h): the device-independent modifier masks.
pub(super) const FLAG_SHIFT: u64 = 0x0002_0000;
pub(super) const FLAG_CONTROL: u64 = 0x0004_0000;
pub(super) const FLAG_ALTERNATE: u64 = 0x0008_0000;
pub(super) const FLAG_COMMAND: u64 = 0x0010_0000;

/// The macOS modifier key and flag for a recorded one; the recorded `Win` is Command.
pub(super) fn modifier(m: Modifier) -> (CGKeyCode, u64) {
    match m {
        Modifier::Ctrl => (KeyCode::CONTROL, FLAG_CONTROL),
        Modifier::Alt => (KeyCode::OPTION, FLAG_ALTERNATE),
        Modifier::Shift => (KeyCode::SHIFT, FLAG_SHIFT),
        Modifier::Win => (KeyCode::COMMAND, FLAG_COMMAND),
    }
}

/// The virtual key for a named (layout-independent) key (from <Carbon/Carbon.h>). `Delete`
/// is the forward delete, as on Windows; `Backspace` is macOS's "delete" key.
pub(super) fn named_code(key: KeyName) -> Option<CGKeyCode> {
    Some(match key {
        KeyName::Return => KeyCode::RETURN,
        KeyName::Tab => KeyCode::TAB,
        KeyName::Escape => KeyCode::ESCAPE,
        KeyName::Delete => KeyCode::FORWARD_DELETE,
        KeyName::Backspace => KeyCode::DELETE,
        KeyName::Up => KeyCode::UP_ARROW,
        KeyName::Down => KeyCode::DOWN_ARROW,
        KeyName::Left => KeyCode::LEFT_ARROW,
        KeyName::Right => KeyCode::RIGHT_ARROW,
        KeyName::PageUp => KeyCode::PAGE_UP,
        KeyName::PageDown => KeyCode::PAGE_DOWN,
        KeyName::Home => KeyCode::HOME,
        KeyName::End => KeyCode::END,
        KeyName::Space => KeyCode::SPACE,
        KeyName::Function(n) => function_key(n)?,
        KeyName::Char(_) | KeyName::Other => return None,
    })
}

/// F1..F12. The macOS codes are not contiguous, so this is a table, not an offset.
fn function_key(n: u8) -> Option<CGKeyCode> {
    Some(match n {
        1 => KeyCode::F1,
        2 => KeyCode::F2,
        3 => KeyCode::F3,
        4 => KeyCode::F4,
        5 => KeyCode::F5,
        6 => KeyCode::F6,
        7 => KeyCode::F7,
        8 => KeyCode::F8,
        9 => KeyCode::F9,
        10 => KeyCode::F10,
        11 => KeyCode::F11,
        12 => KeyCode::F12,
        _ => return None,
    })
}

/// The US-ANSI virtual key for a letter or digit (kVK_ANSI_*), the fallback when the
/// current layout has no key for it.
pub(super) fn ansi_code(c: char) -> Option<CGKeyCode> {
    Some(match c.to_ascii_lowercase() {
        'a' => 0x00,
        's' => 0x01,
        'd' => 0x02,
        'f' => 0x03,
        'h' => 0x04,
        'g' => 0x05,
        'z' => 0x06,
        'x' => 0x07,
        'c' => 0x08,
        'v' => 0x09,
        'b' => 0x0B,
        'q' => 0x0C,
        'w' => 0x0D,
        'e' => 0x0E,
        'r' => 0x0F,
        'y' => 0x10,
        't' => 0x11,
        '1' => 0x12,
        '2' => 0x13,
        '3' => 0x14,
        '4' => 0x15,
        '6' => 0x16,
        '5' => 0x17,
        '9' => 0x19,
        '7' => 0x1A,
        '8' => 0x1C,
        '0' => 0x1D,
        'o' => 0x1F,
        'u' => 0x20,
        'i' => 0x22,
        'p' => 0x23,
        'l' => 0x25,
        'j' => 0x26,
        'k' => 0x28,
        'n' => 0x2D,
        'm' => 0x2E,
        _ => return None,
    })
}

/// The key for `key`: named keys by table, characters by the layout, then US-ANSI.
pub(super) fn key_code(key: KeyName, layout: impl Fn(char) -> Option<CGKeyCode>) -> Option<CGKeyCode> {
    match key {
        KeyName::Char(c) => layout(c.to_ascii_lowercase()).or_else(|| ansi_code(c)),
        other => named_code(other),
    }
}

/// `mods` held around one tap of `key`: modifiers down in order, the key down and up with
/// every modifier's flag, modifiers up in reverse, each event carrying the flags still held.
pub(super) fn chord_steps(mods: &[Modifier], key: KeyName, layout: impl Fn(char) -> Option<CGKeyCode>) -> Option<Vec<Step>> {
    let code = key_code(key, layout)?;
    let mut steps = Vec::with_capacity(mods.len() * 2 + 2);
    let mut flags = 0u64;
    for &m in mods {
        let (mcode, mflag) = modifier(m);
        flags |= mflag;
        steps.push(Step::Key { code: mcode, down: true, flags });
    }
    steps.push(Step::Key { code, down: true, flags });
    steps.push(Step::Key { code, down: false, flags });
    for &m in mods.iter().rev() {
        let (mcode, mflag) = modifier(m);
        flags &= !mflag;
        steps.push(Step::Key { code: mcode, down: false, flags });
    }
    Some(steps)
}

/// A recorded shortcut (`Ctrl+S`, `Win+F4`) as key events; `None` for an unknown label.
pub(super) fn combo_steps(combo: &str, layout: impl Fn(char) -> Option<CGKeyCode>) -> Option<Vec<Step>> {
    let (mods, key) = input::parse_combo(combo)?;
    chord_steps(&mods, key, layout)
}

/// Replace the focused field's contents with `text`: select all with Cmd+A unless the
/// field was already selected through Accessibility (`select_all_by_key` false), clear the
/// selection with Backspace, then type each character down and up.
pub(super) fn replace_text_steps(
    text: &str,
    select_all_by_key: bool,
    layout: impl Fn(char) -> Option<CGKeyCode>,
) -> Option<Vec<Step>> {
    let mut steps = if select_all_by_key { chord_steps(&[Modifier::Win], KeyName::Char('a'), layout)? } else { Vec::new() };
    steps.push(Step::Key { code: KeyCode::DELETE, down: true, flags: 0 });
    steps.push(Step::Key { code: KeyCode::DELETE, down: false, flags: 0 });
    for ch in text.chars() {
        steps.push(Step::Text { ch, down: true });
        steps.push(Step::Text { ch, down: false });
    }
    Some(steps)
}

/// Post `steps` in order through `post`. On the first failure, every key still down is
/// released, newest first and best effort, and that first error is returned — a failed
/// key never leaves a modifier held, and a failed release never masks the original error.
pub(super) fn run_steps<E: std::fmt::Display>(steps: &[Step], mut post: impl FnMut(&Step) -> Result<(), E>) -> Result<(), E> {
    // The key-up still owed for every key that went down — virtual keys and typed text alike.
    let mut held: Vec<Step> = Vec::new();
    for step in steps {
        if let Err(first) = post(step) {
            for release in held.iter().rev() {
                if let Err(e) = post(release) {
                    eprintln!("bf-teach: could not release {release:?} after a failed key event: {e}");
                }
            }
            return Err(first);
        }
        match *step {
            Step::Key { code, down: true, .. } => held.push(Step::Key { code, down: false, flags: 0 }),
            Step::Text { ch, down: true } => held.push(Step::Text { ch, down: false }),
            up => held.retain(|h| !same_key(h, &up)),
        }
    }
    Ok(())
}

/// The same key (or typed character), ignoring direction and flags.
fn same_key(a: &Step, b: &Step) -> bool {
    match (a, b) {
        (Step::Key { code: x, .. }, Step::Key { code: y, .. }) => x == y,
        (Step::Text { ch: x, .. }, Step::Text { ch: y, .. }) => x == y,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layout with no keys of its own: everything falls back to US-ANSI.
    fn ansi(_: char) -> Option<CGKeyCode> {
        None
    }

    #[test]
    fn regression_shortcut_letters_are_real_keycodes_with_flags_not_keycode_0() {
        // Win+S → Command down, S (kVK_ANSI_S = 0x01) with the Command flag, Command up.
        assert_eq!(
            combo_steps("Win+S", ansi).unwrap(),
            vec![
                Step::Key { code: KeyCode::COMMAND, down: true, flags: FLAG_COMMAND },
                Step::Key { code: 0x01, down: true, flags: FLAG_COMMAND },
                Step::Key { code: 0x01, down: false, flags: FLAG_COMMAND },
                Step::Key { code: KeyCode::COMMAND, down: false, flags: 0 },
            ]
        );
        let steps = combo_steps("Ctrl+Alt+Shift+Win+C", ansi).unwrap();
        let all = FLAG_CONTROL | FLAG_ALTERNATE | FLAG_SHIFT | FLAG_COMMAND;
        assert_eq!(steps[4], Step::Key { code: 0x08, down: true, flags: all });
        assert_eq!(steps.last(), Some(&Step::Key { code: KeyCode::CONTROL, down: false, flags: 0 }));
    }

    #[test]
    fn regression_the_layout_decides_which_key_types_a_letter() {
        // AZERTY: `a` is the key at kVK_ANSI_Q (0x0C), and keycode 0 types `q`.
        let azerty = |c: char| match c {
            'a' => Some(0x0C),
            'q' => Some(0x00),
            _ => None,
        };
        assert_eq!(key_code(KeyName::Char('a'), azerty), Some(0x0C));
        assert_eq!(key_code(KeyName::Char('q'), azerty), Some(0x00));
        // Not in the layout's map: the ANSI fallback.
        assert_eq!(key_code(KeyName::Char('s'), azerty), Some(0x01));
    }

    #[test]
    fn regression_ansi_fallback_covers_every_letter_and_digit_uniquely() {
        let mut seen = std::collections::HashSet::new();
        for c in ('a'..='z').chain('0'..='9') {
            let code = ansi_code(c).unwrap_or_else(|| panic!("no ANSI key for {c}"));
            assert!(seen.insert(code), "{c} shares keycode {code:#04x}");
            assert_eq!(ansi_code(c.to_ascii_uppercase()), Some(code));
        }
        assert_eq!(ansi_code('a'), Some(0x00));
        assert_eq!(ansi_code('é'), None);
    }

    #[test]
    fn regression_named_keys_use_the_carbon_table() {
        // F2 and F3 are 0x78 and 0x63: `0x7A + (n - 1)` sent the wrong keys.
        let f = [0x7A, 0x78, 0x63, 0x76, 0x60, 0x61, 0x62, 0x64, 0x65, 0x6D, 0x67, 0x6F];
        for (i, code) in f.into_iter().enumerate() {
            assert_eq!(named_code(KeyName::Function(i as u8 + 1)), Some(code), "F{}", i + 1);
        }
        assert_eq!(named_code(KeyName::Function(13)), None);
        assert_eq!(named_code(KeyName::Backspace), Some(0x33));
        assert_eq!(named_code(KeyName::Delete), Some(0x75));
        assert_eq!(named_code(KeyName::Left), Some(0x7B));
        assert_eq!(named_code(KeyName::Right), Some(0x7C));
        assert_eq!(named_code(KeyName::Down), Some(0x7D));
        assert_eq!(named_code(KeyName::Up), Some(0x7E));
        assert_eq!(named_code(KeyName::Return), Some(0x24));
        assert_eq!(named_code(KeyName::Other), None);
        assert_eq!(modifier(Modifier::Win), (0x37, FLAG_COMMAND));
        assert_eq!(modifier(Modifier::Ctrl), (0x3B, FLAG_CONTROL));
        assert_eq!(modifier(Modifier::Alt), (0x3A, FLAG_ALTERNATE));
        assert_eq!(modifier(Modifier::Shift), (0x38, FLAG_SHIFT));
        assert_eq!(combo_steps("Meta+A", ansi), None);
        assert_eq!(
            combo_steps("Delete", ansi).unwrap(),
            vec![Step::Key { code: 0x75, down: true, flags: 0 }, Step::Key { code: 0x75, down: false, flags: 0 }]
        );
    }

    #[test]
    fn regression_a_failed_text_key_up_is_retried_before_returning() {
        let steps = [Step::Text { ch: 'x', down: true }, Step::Text { ch: 'x', down: false }];
        let mut posted = Vec::new();
        let r = run_steps(&steps, |s| {
            posted.push(*s);
            if posted.len() == 2 { Err("key up failed") } else { Ok(()) }
        });
        assert_eq!(r, Err("key up failed"));
        // The failed key-up is still owed, so it is posted once more.
        assert_eq!(posted, vec![steps[0], steps[1], steps[1]]);
    }

    #[test]
    fn regression_replace_text_selects_clears_then_types_with_key_ups() {
        let steps = replace_text_steps("hé", true, ansi).unwrap();
        assert_eq!(&steps[..4], &combo_steps("Win+A", ansi).unwrap()[..]);
        assert_eq!(
            &steps[4..],
            &[
                Step::Key { code: 0x33, down: true, flags: 0 },
                Step::Key { code: 0x33, down: false, flags: 0 },
                Step::Text { ch: 'h', down: true },
                Step::Text { ch: 'h', down: false },
                Step::Text { ch: 'é', down: true },
                Step::Text { ch: 'é', down: false },
            ]
        );
        // Selected through Accessibility: no Cmd+A at all; empty text only clears.
        assert_eq!(
            replace_text_steps("", false, ansi).unwrap(),
            vec![Step::Key { code: 0x33, down: true, flags: 0 }, Step::Key { code: 0x33, down: false, flags: 0 }]
        );
    }

    #[test]
    fn regression_a_failed_key_releases_held_modifiers_and_returns_the_first_error() {
        let steps = combo_steps("Ctrl+Shift+S", ansi).unwrap();
        let mut posted = Vec::new();
        // The S key-down (index 2) fails, and so does the first release attempt.
        let mut n = 0;
        let r = run_steps(&steps, |s| {
            n += 1;
            posted.push(*s);
            match n {
                3 => Err("key down failed"),
                4 => Err("release failed"),
                _ => Ok(()),
            }
        });
        assert_eq!(r, Err("key down failed"));
        assert_eq!(
            &posted[3..],
            &[
                Step::Key { code: KeyCode::SHIFT, down: false, flags: 0 },
                Step::Key { code: KeyCode::CONTROL, down: false, flags: 0 },
            ]
        );
        // Success posts exactly the plan.
        let mut all = Vec::new();
        assert_eq!(run_steps::<&str>(&steps, |s| Ok(all.push(*s))), Ok(()));
        assert_eq!(all, steps);
    }
}
