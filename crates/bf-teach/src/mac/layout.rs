//! The current keyboard layout's character → keycode map, built once per chord or text run,
//! so a shortcut letter goes out on the key that types it (AZERTY's `a` is US-ANSI's `q`).
//!
//! Built through Quartz rather than Text Input Sources: "the system translates the virtual
//! key code in a keyboard event into a Unicode string based on the keyboard ID in the event
//! source" (CGEvent.h), so creating one keyboard event per keycode and reading its string
//! back is the layout's translation. `TISCopyCurrentKeyboardLayoutInputSource` +
//! `UCKeyTranslate` would do the same but asserts it runs on the main queue on current macOS,
//! and replay runs on its own thread while the helper's main thread reads stdin.

use core_foundation::base::{CFRelease, CFTypeRef};
use core_graphics::event::CGKeyCode;
use std::collections::HashMap;
use std::ffi::{c_ulong, c_void};

type Raw = *mut c_void;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceCreate(state_id: i32) -> Raw;
    fn CGEventCreateKeyboardEvent(source: Raw, keycode: CGKeyCode, keydown: bool) -> Raw;
    fn CGEventKeyboardGetUnicodeString(event: Raw, max_len: c_ulong, actual_len: *mut c_ulong, buf: *mut u16);
}

/// kCGEventSourceStateCombinedSessionState.
const COMBINED_SESSION_STATE: i32 = 0;
/// The ordinary (non-keypad, non-function) key range of every Apple layout.
const LAST_TYPING_KEY: CGKeyCode = 0x32;

pub(super) struct Layout(HashMap<char, CGKeyCode>);

impl Layout {
    /// The layout active now. Empty (so every lookup takes the US-ANSI fallback) when
    /// Quartz cannot create events, which only happens without a window session.
    pub(super) fn current() -> Self {
        let mut map = HashMap::new();
        // SAFETY: plain Quartz calls; every object created here is released here, and the
        // buffer outlives the call that fills it.
        unsafe {
            let source = CGEventSourceCreate(COMBINED_SESSION_STATE);
            for code in 0..=LAST_TYPING_KEY {
                let event = CGEventCreateKeyboardEvent(source, code, true);
                if event.is_null() {
                    continue;
                }
                let mut buf = [0u16; 4];
                let mut len: c_ulong = 0;
                CGEventKeyboardGetUnicodeString(event, buf.len() as c_ulong, &mut len, buf.as_mut_ptr());
                CFRelease(event as CFTypeRef);
                if let Some(c) = typed_char(&buf[..(len as usize).min(buf.len())]) {
                    // The first key that types a character wins (some layouts repeat one).
                    map.entry(c).or_insert(code);
                }
            }
            if !source.is_null() {
                CFRelease(source as CFTypeRef);
            }
        }
        Layout(map)
    }

    pub(super) fn code(&self, c: char) -> Option<CGKeyCode> {
        self.0.get(&c).copied()
    }
}

/// The lower-case letter or digit one key types, from its UTF-16 string; `None` for a key
/// that types nothing, a control character or more than one character.
pub(super) fn typed_char(utf16: &[u16]) -> Option<char> {
    let mut chars = char::decode_utf16(utf16.iter().copied());
    let c = chars.next()?.ok()?;
    if chars.next().is_some() || !c.is_alphanumeric() {
        return None;
    }
    let mut lower = c.to_lowercase();
    let l = lower.next()?;
    lower.next().is_none().then_some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_typed_char_keeps_single_letters_and_digits() {
        assert_eq!(typed_char(&[u16::from(b'q')]), Some('q'));
        assert_eq!(typed_char(&[u16::from(b'Q')]), Some('q'));
        assert_eq!(typed_char(&[u16::from(b'7')]), Some('7'));
        assert_eq!(typed_char(&[0xE9]), Some('é'));
        assert_eq!(typed_char(&[]), None);
        assert_eq!(typed_char(&[0x0D]), None); // Return's carriage return
        assert_eq!(typed_char(&[u16::from(b';')]), None);
        assert_eq!(typed_char(&[u16::from(b'a'), u16::from(b'b')]), None);
    }
}
