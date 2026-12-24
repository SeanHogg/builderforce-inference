//! The current keyboard layout's character → keycode map, so a shortcut letter goes out on
//! the key that types it (AZERTY's `a` is US-ANSI's `q`). Proven per layout in CI by
//! `tests/mac_layout.rs` (French AZERTY and Dvorak).
//!
//! Two sources, best first:
//! 1. The layout's own `uchr` table through `UCKeyTranslate`. Text Input Sources must be read
//!    on the main thread on current macOS, and replay runs on its own thread, so the table is
//!    captured on the main thread ([`capture_main_thread`]: by the helper before it starts
//!    serving, and again on every input-source change, see [`super::main_loop`]).
//!    `UCKeyTranslate`, a pure function over that table, then runs on any thread.
//! 2. Without a capture: one Quartz keyboard event per keycode, reading back the string "the
//!    system translates … based on the keyboard ID in the event source" (CGEvent.h).
//!
//! A lookup that finds fewer than 26 letters says so once on stderr; every missing letter
//! then takes the US-ANSI fallback in [`super::keys`].

use core_foundation::base::{CFRelease, CFTypeRef, TCFType};
use core_foundation::data::{CFData, CFDataRef};
use core_foundation::string::CFStringRef;
use core_graphics::event::CGKeyCode;
use std::collections::HashMap;
use std::ffi::{c_ulong, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

type Raw = *mut c_void;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceCreate(state_id: i32) -> Raw;
    fn CGEventCreateKeyboardEvent(source: Raw, keycode: CGKeyCode, keydown: bool) -> Raw;
    fn CGEventKeyboardGetUnicodeString(event: Raw, max_len: c_ulong, actual_len: *mut c_ulong, buf: *mut u16);
}

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    fn TISCopyCurrentKeyboardLayoutInputSource() -> Raw;
    fn TISGetInputSourceProperty(source: Raw, key: CFStringRef) -> *const c_void;
    static kTISPropertyUnicodeKeyLayoutData: CFStringRef;
    fn LMGetKbdType() -> u8;
    fn UCKeyTranslate(
        layout: *const c_void,
        keycode: u16,
        action: u16,
        modifiers: u32,
        keyboard_type: u32,
        options: u32,
        dead_key_state: *mut u32,
        max_len: c_ulong,
        actual_len: *mut c_ulong,
        buf: *mut u16,
    ) -> i32;
}

/// kCGEventSourceStateCombinedSessionState.
const COMBINED_SESSION_STATE: i32 = 0;
/// kUCKeyActionDown, kUCKeyTranslateNoDeadKeysMask.
const KEY_ACTION_DOWN: u16 = 0;
const NO_DEAD_KEYS: u32 = 1;
/// The ordinary (non-keypad, non-function) key range of every Apple layout.
const LAST_TYPING_KEY: CGKeyCode = 0x32;

/// The `uchr` table captured on the main thread, as u64 words so `UCKeyTranslate` reads
/// an aligned structure; with the keyboard type it was captured for.
struct Captured {
    words: Vec<u64>,
    keyboard_type: u32,
}

static CAPTURED: Mutex<Option<Captured>> = Mutex::new(None);
static WARNED: AtomicBool = AtomicBool::new(false);

/// Capture the current layout's table. Call on the main thread only (Text Input Sources
/// assert it). The helper re-runs it on every input-source change ([`super::main_loop`]).
pub(crate) fn capture_main_thread() {
    // SAFETY: TIS calls on the main thread; the input source is released here, and the
    // layout data (owned by the source) is copied out before that.
    let captured = unsafe {
        let source = TISCopyCurrentKeyboardLayoutInputSource();
        if source.is_null() {
            None
        } else {
            let data = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData);
            let words = (!data.is_null()).then(|| {
                let bytes = CFData::wrap_under_get_rule(data as CFDataRef);
                let bytes = bytes.bytes();
                let mut words = vec![0u64; bytes.len().div_ceil(8)];
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr() as *mut u8, bytes.len());
                words
            });
            CFRelease(source as CFTypeRef);
            words.map(|words| Captured { words, keyboard_type: u32::from(LMGetKbdType()) })
        }
    };
    *CAPTURED.lock().unwrap_or_else(|p| p.into_inner()) = captured;
}

pub(crate) struct Layout(HashMap<char, CGKeyCode>);

impl Layout {
    /// The layout active now: the captured table when there is one, else Quartz readback.
    pub(crate) fn current() -> Self {
        let from_table = {
            let captured = CAPTURED.lock().unwrap_or_else(|p| p.into_inner());
            captured.as_ref().map(|c| build(|code| translate(c, code)))
        };
        let layout = Layout(from_table.unwrap_or_else(|| build(readback)));
        if layout.letters() < 26 && !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "bf-teach: the keyboard-layout lookup found {} of 26 letters; shortcuts on the rest use US-ANSI key positions",
                layout.letters()
            );
        }
        layout
    }

    /// The Quartz-readback map only (no captured table) — what `tests/mac_layout.rs` checks.
    pub(crate) fn from_readback() -> Self {
        Layout(build(readback))
    }

    pub(crate) fn code(&self, c: char) -> Option<CGKeyCode> {
        self.0.get(&c).copied()
    }

    fn letters(&self) -> usize {
        ('a'..='z').filter(|c| self.0.contains_key(c)).count()
    }
}

/// The char → keycode map over the typing keys; the first key that types a character wins.
fn build(mut typed: impl FnMut(CGKeyCode) -> Vec<u16>) -> HashMap<char, CGKeyCode> {
    let mut map = HashMap::new();
    for code in 0..=LAST_TYPING_KEY {
        if let Some(c) = typed_char(&typed(code)) {
            map.entry(c).or_insert(code);
        }
    }
    map
}

/// What `code` types, unmodified, under the captured table.
fn translate(c: &Captured, code: CGKeyCode) -> Vec<u16> {
    let mut buf = [0u16; 4];
    let mut len: c_ulong = 0;
    let mut dead = 0u32;
    // SAFETY: `words` holds a whole `uchr` table copied from the layout, aligned; the buffer
    // outlives the call.
    let status = unsafe {
        UCKeyTranslate(
            c.words.as_ptr() as *const c_void,
            code,
            KEY_ACTION_DOWN,
            0,
            c.keyboard_type,
            NO_DEAD_KEYS,
            &mut dead,
            buf.len() as c_ulong,
            &mut len,
            buf.as_mut_ptr(),
        )
    };
    if status != 0 {
        return Vec::new();
    }
    buf[..(len as usize).min(buf.len())].to_vec()
}

/// What `code` types according to a Quartz keyboard event created for it.
fn readback(code: CGKeyCode) -> Vec<u16> {
    let mut buf = [0u16; 4];
    let mut len: c_ulong = 0;
    // SAFETY: plain Quartz calls; every object created here is released here.
    unsafe {
        let source = CGEventSourceCreate(COMBINED_SESSION_STATE);
        let event = CGEventCreateKeyboardEvent(source, code, true);
        if !event.is_null() {
            CGEventKeyboardGetUnicodeString(event, buf.len() as c_ulong, &mut len, buf.as_mut_ptr());
            CFRelease(event as CFTypeRef);
        }
        if !source.is_null() {
            CFRelease(source as CFTypeRef);
        }
    }
    buf[..(len as usize).min(buf.len())].to_vec()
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

    #[test]
    fn regression_build_keeps_the_first_key_for_a_character() {
        // Keys 0 and 1 both type `a`; key 2 types nothing.
        let map = build(|code| match code {
            0 | 1 => vec![u16::from(b'a')],
            3 => vec![u16::from(b'Z')],
            _ => vec![],
        });
        assert_eq!(map.get(&'a'), Some(&0));
        assert_eq!(map.get(&'z'), Some(&3));
        assert_eq!(map.len(), 2);
    }
}
