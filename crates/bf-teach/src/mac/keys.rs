//! The input-injection half of the macOS platform: `CGEvent` keys, text and clicks. The
//! shortcut labels are parsed once by the shared [`input::parse_combo`]; this module only
//! maps the result to macOS virtual key codes.

use crate::input::{self, Modifier};
use crate::platform::KeyName;
use anyhow::{anyhow, Result};
use core_graphics::event::{CGEvent, CGEventTapLocation, CGEventType, CGKeyCode, CGMouseButton, KeyCode};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use core_graphics::geometry::CGPoint;

/// What one recorded key becomes on macOS: a virtual key, or a character typed through a
/// Unicode keyboard event (letters and digits, which have no layout-independent code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MacKey {
    Code(CGKeyCode),
    Char(char),
}

/// The macOS virtual key for a recorded key (from <Carbon/Carbon.h>). `Delete` is the
/// forward delete, as on Windows; `None` for a key replay does not send.
pub(super) fn key_code(key: KeyName) -> Option<MacKey> {
    Some(MacKey::Code(match key {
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
        KeyName::Char(c) => return Some(MacKey::Char(c)),
        KeyName::Other => return None,
    }))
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

/// The macOS modifier key for a recorded one; the recorded `Win` is Command.
pub(super) fn modifier_code(m: Modifier) -> CGKeyCode {
    match m {
        Modifier::Ctrl => KeyCode::CONTROL,
        Modifier::Alt => KeyCode::OPTION,
        Modifier::Shift => KeyCode::SHIFT,
        Modifier::Win => KeyCode::COMMAND,
    }
}

/// A recorded shortcut as macOS modifier codes and the key itself.
pub(super) fn parse_combo(combo: &str) -> Option<(Vec<CGKeyCode>, MacKey)> {
    let (mods, key) = input::parse_combo(combo)?;
    Some((mods.into_iter().map(modifier_code).collect(), key_code(key)?))
}

fn source() -> Result<CGEventSource> {
    CGEventSource::new(CGEventSourceStateID::CombinedSessionState).map_err(|_| anyhow!("no CGEventSource"))
}

/// One key press or release through the session event tap.
fn key(code: CGKeyCode, down: bool) -> Result<()> {
    let ev = CGEvent::new_keyboard_event(source()?, code, down).map_err(|_| anyhow!("could not create a key event"))?;
    ev.post(CGEventTapLocation::AnnotatedSession);
    Ok(())
}

/// Press and release one key.
pub(super) fn tap(code: CGKeyCode) -> Result<()> {
    key(code, true)?;
    key(code, false)
}

/// Type one character through a Unicode keyboard event (down and up).
pub(super) fn unicode(c: char) -> Result<()> {
    let text = c.to_string();
    for down in [true, false] {
        let ev = CGEvent::new_keyboard_event(source()?, 0, down).map_err(|_| anyhow!("could not create a key event"))?;
        ev.set_string(&text);
        ev.post(CGEventTapLocation::AnnotatedSession);
    }
    Ok(())
}

/// Press one key as resolved by [`key_code`].
pub(super) fn press(key: MacKey) -> Result<()> {
    match key {
        MacKey::Code(code) => tap(code),
        MacKey::Char(c) => unicode(c),
    }
}

/// `mods` held down around `key`; every modifier is released even when the key fails.
pub(super) fn chord(mods: &[CGKeyCode], key: MacKey) -> Result<()> {
    for m in mods {
        self::key(*m, true)?;
    }
    let r = press(key);
    for m in mods.iter().rev() {
        self::key(*m, false)?;
    }
    r
}

/// A left click at a screen point, while the input hook ignores injected input.
pub(super) fn click_at(x: i32, y: i32) -> Result<()> {
    input::injecting(|| {
        let point = CGPoint::new(f64::from(x), f64::from(y));
        for t in [CGEventType::LeftMouseDown, CGEventType::LeftMouseUp] {
            let ev = CGEvent::new_mouse_event(source()?, t, point, CGMouseButton::Left)
                .map_err(|_| anyhow!("could not create a mouse event"))?;
            ev.post(CGEventTapLocation::AnnotatedSession);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_function_keys_use_the_carbon_table_not_an_offset() {
        // F2 and F3 are 0x78 and 0x63: `0x7A + (n - 1)` sent the wrong keys.
        assert_eq!(key_code(KeyName::Function(1)), Some(MacKey::Code(0x7A)));
        assert_eq!(key_code(KeyName::Function(2)), Some(MacKey::Code(0x78)));
        assert_eq!(key_code(KeyName::Function(3)), Some(MacKey::Code(0x63)));
        assert_eq!(key_code(KeyName::Function(12)), Some(MacKey::Code(0x6F)));
        assert_eq!(key_code(KeyName::Function(13)), None);
    }

    #[test]
    fn regression_shortcuts_map_win_to_command_and_letters_to_text() {
        assert_eq!(parse_combo("Win+A"), Some((vec![KeyCode::COMMAND], MacKey::Char('a'))));
        assert_eq!(
            parse_combo("Ctrl+Alt+Shift+Enter"),
            Some((vec![KeyCode::CONTROL, KeyCode::OPTION, KeyCode::SHIFT], MacKey::Code(KeyCode::RETURN)))
        );
        assert_eq!(parse_combo("Delete"), Some((vec![], MacKey::Code(KeyCode::FORWARD_DELETE))));
        assert_eq!(parse_combo("Meta+A"), None);
    }
}
