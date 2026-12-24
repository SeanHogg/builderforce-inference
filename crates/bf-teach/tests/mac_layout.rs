//! Proves the macOS keyboard-layout lookup against real layouts: select French AZERTY (and
//! Dvorak when installed) as the input source, check which key types `a`, `q` and `o`, then
//! restore the original source. Runs on the CI's macOS runners (release.yml); `harness =
//! false` so `main` — and every Text Input Sources call — is on the process's main thread.
//!
//! Both lookups are reported: the captured `uchr` table replay uses, and the Quartz readback
//! fallback. The captured table must be right; the readback line shows whether the fallback
//! follows the layout too.

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("mac_layout: macOS only, nothing to prove here");
}

#[cfg(target_os = "macos")]
fn main() {
    std::process::exit(mac::run());
}

#[cfg(target_os = "macos")]
mod mac {
    use bf_teach::mac_layout_probe as probe;
    use core_foundation::array::{CFArray, CFArrayRef};
    use core_foundation::base::{CFRelease, CFType, CFTypeRef, TCFType};
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::runloop::{kCFRunLoopDefaultMode, CFRunLoopRunInMode};
    use core_foundation::string::{CFString, CFStringRef};
    use std::ffi::c_void;

    type Raw = *mut c_void;

    #[link(name = "Carbon", kind = "framework")]
    extern "C" {
        fn TISCreateInputSourceList(properties: CFTypeRef, include_all_installed: bool) -> CFArrayRef;
        fn TISCopyCurrentKeyboardInputSource() -> Raw;
        fn TISGetInputSourceProperty(source: Raw, key: CFStringRef) -> *const c_void;
        fn TISEnableInputSource(source: Raw) -> i32;
        fn TISSelectInputSource(source: Raw) -> i32;
        static kTISPropertyInputSourceID: CFStringRef;
    }

    /// An input source by id, owned (+1).
    fn source(id: &str) -> Option<CFType> {
        // SAFETY: TIS calls on the main thread; the list is owned by `CFArray`, and the one
        // element kept is retained by `CFType`.
        unsafe {
            let key = CFString::wrap_under_get_rule(kTISPropertyInputSourceID);
            let props = CFDictionary::from_CFType_pairs(&[(key, CFString::new(id))]);
            let list = TISCreateInputSourceList(props.as_CFTypeRef(), true);
            if list.is_null() {
                return None;
            }
            let list: CFArray<CFType> = CFArray::wrap_under_create_rule(list);
            let first = list.get(0).map(|s| (*s).clone());
            first
        }
    }

    fn source_id(src: Raw) -> String {
        // SAFETY: the id is a CFString owned by the source (get rule).
        unsafe {
            let id = TISGetInputSourceProperty(src, kTISPropertyInputSourceID);
            if id.is_null() {
                return String::new();
            }
            CFString::wrap_under_get_rule(id as CFStringRef).to_string()
        }
    }

    fn current_id() -> String {
        // SAFETY: +1 source, released here.
        unsafe {
            let cur = TISCopyCurrentKeyboardInputSource();
            if cur.is_null() {
                return String::new();
            }
            let id = source_id(cur);
            CFRelease(cur as CFTypeRef);
            id
        }
    }

    /// Select `src` and let the switch land (it is applied through the run loop).
    fn select(src: &CFType, id: &str) -> bool {
        let raw = src.as_CFTypeRef() as Raw;
        // SAFETY: `raw` is a live input source.
        unsafe {
            TISEnableInputSource(raw);
            let status = TISSelectInputSource(raw);
            if status != 0 {
                println!("mac_layout: TISSelectInputSource({id}) returned {status}");
            }
            for _ in 0..20 {
                if current_id() == id {
                    return true;
                }
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.1, 0);
            }
        }
        current_id() == id
    }

    fn hex(code: Option<u16>) -> String {
        code.map(|c| format!("{c:#04x}")).unwrap_or_else(|| "none".into())
    }

    /// One layout: select it, capture as the helper does, check `want`. Returns failures.
    fn prove(id: &str, want: &[(char, u16)], required: bool) -> usize {
        let Some(src) = source(id) else {
            println!("mac_layout: {id} is not installed{}", if required { " — FAIL" } else { ", skipped" });
            return usize::from(required);
        };
        if !select(&src, id) {
            println!("mac_layout: could not select {id} (current is {}) — FAIL", current_id());
            return 1;
        }
        probe::capture_main_thread();
        let mut failures = 0;
        for &(c, code) in want {
            let table = probe::code(c);
            let readback = probe::readback_code(c);
            let ok = table == Some(code);
            failures += usize::from(!ok);
            println!(
                "mac_layout: {id}: '{c}' -> table {} readback {} (want {code:#04x}) {}",
                hex(table),
                hex(readback),
                if ok { "ok" } else { "FAIL" }
            );
        }
        failures
    }

    pub fn run() -> i32 {
        // SAFETY: +1 source, kept to restore and released at the end.
        let original = unsafe { TISCopyCurrentKeyboardInputSource() };
        let original_id = if original.is_null() { String::new() } else { source_id(original) };
        println!("mac_layout: current input source {original_id}");
        let mut failures = 0;
        // AZERTY: `a` is the key at kVK_ANSI_Q, `q` the key at kVK_ANSI_A.
        failures += prove("com.apple.keylayout.French", &[('a', 0x0C), ('q', 0x00)], true);
        // Dvorak: `a` stays at kVK_ANSI_A, `o` is the key at kVK_ANSI_S.
        failures += prove("com.apple.keylayout.Dvorak", &[('a', 0x00), ('o', 0x01)], false);
        if !original.is_null() {
            // SAFETY: `original` is the live source copied above.
            unsafe {
                TISSelectInputSource(original);
                CFRelease(original as CFTypeRef);
            }
        }
        println!("mac_layout: restored {original_id}; {failures} failure(s)");
        i32::from(failures > 0)
    }
}
