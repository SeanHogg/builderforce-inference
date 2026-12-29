//! The Accessibility (AX) half of the macOS platform: permission, element lookup, the
//! attributes a recorded step needs, and the search replay uses — the macOS counterpart of
//! `win/uia.rs`. The identity rule and the bounded walk are the shared [`crate::search`].
//!
//! The `accessibility` 0.2 crate wraps the typed attributes (role, title, children…); the
//! ones it does not (the element under a point, the focused element, the pid, position and
//! size) go straight to `accessibility-sys`.

use crate::search;
use accessibility::{AXAttribute, AXUIElement, AXUIElementAttributes};
use accessibility_sys::{
    error_string, kAXErrorAPIDisabled, kAXErrorSuccess, kAXFocusedUIElementAttribute, kAXNumberOfCharactersAttribute,
    kAXPositionAttribute, kAXSelectedTextRangeAttribute, kAXSizeAttribute, kAXTrustedCheckOptionPrompt,
    kAXValueTypeCFRange, kAXValueTypeCGPoint, kAXValueTypeCGSize, AXError, AXIsProcessTrustedWithOptions,
    AXUIElementCopyElementAtPosition, AXUIElementGetPid, AXUIElementRef, AXValueCreate, AXValueGetTypeID,
    AXValueGetValue, AXValueRef, AXValueType,
};
use anyhow::{anyhow, bail, Result};
use core_foundation::base::{CFIndex, CFRange, CFType, CFTypeRef, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::CFString;
use core_graphics::geometry::{CGPoint, CGSize};
use std::ffi::c_void;

/// The maximum attribute string length, so a walk does not copy megabytes from one
/// broken node.
const MAX_ATTR_LEN: usize = 4096;
/// How many parents `window_of` climbs before giving up on a detached element.
const MAX_DEPTH: usize = 64;

const PERMISSION: &str =
    "BuilderForce Desktop needs Accessibility permission (System Settings → Privacy & Security → Accessibility); grant it and try again";

/// Whether this process may drive the UI; prompts for permission the first time.
pub(super) fn ensure_trusted() -> Result<()> {
    // SAFETY: `kAXTrustedCheckOptionPrompt` is a constant CFString owned by the framework.
    let key = unsafe { CFString::wrap_under_get_rule(kAXTrustedCheckOptionPrompt) };
    let options = CFDictionary::from_CFType_pairs(&[(key, CFBoolean::true_value())]);
    // SAFETY: `options` is a valid CFDictionary holding the one well-known boolean key.
    let trusted = unsafe { AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef()) };
    if trusted {
        Ok(())
    } else {
        bail!("{PERMISSION}")
    }
}

/// The AXErrors that mean "nothing there": kAXErrorInvalidUIElement, kAXErrorCannotComplete,
/// kAXErrorAttributeUnsupported, kAXErrorActionUnsupported, kAXErrorNoValue,
/// kAXErrorParameterizedAttributeUnsupported.
const ABSENT: [AXError; 6] = [-25202, -25204, -25205, -25206, -25212, -25213];

/// What an AXError means for a lookup: success, "nothing there" (`Ok(false)`), or an error
/// worth reporting — above all a missing Accessibility permission, which would otherwise
/// look exactly like "no element".
pub(super) fn lookup_outcome(err: AXError) -> Result<bool> {
    match err {
        e if e == kAXErrorSuccess => Ok(true),
        e if e == kAXErrorAPIDisabled => Err(anyhow!("{PERMISSION}")),
        // A dead element, a busy app (cannot complete), an unsupported attribute or action,
        // no value: nothing to act on. Anything else — a failure, a bad argument — is an error.
        e if ABSENT.contains(&e) => Ok(false),
        other => Err(anyhow!("accessibility error {}", error_string(other))),
    }
}

/// The element under a screen point; `Ok(None)` when there is none.
pub(super) fn element_at(x: i32, y: i32) -> Result<Option<AXUIElement>> {
    let sys = AXUIElement::system_wide();
    let mut out: AXUIElementRef = std::ptr::null_mut();
    // SAFETY: `sys` is a live system-wide element and `out` a valid out-pointer; on success
    // the framework hands back a +1 reference, which `wrap_under_create_rule` owns.
    let err = unsafe { AXUIElementCopyElementAtPosition(sys.as_concrete_TypeRef(), x as f32, y as f32, &mut out) };
    if !lookup_outcome(err)? || out.is_null() {
        return Ok(None);
    }
    Ok(Some(unsafe { AXUIElement::wrap_under_create_rule(out) }))
}

/// The element with keyboard focus, system-wide; `Ok(None)` when nothing has focus.
pub(super) fn focused() -> Result<Option<AXUIElement>> {
    let sys = AXUIElement::system_wide();
    match sys.attribute(&attr(kAXFocusedUIElementAttribute)) {
        Ok(v) => Ok(v.downcast_into::<AXUIElement>()),
        Err(accessibility::Error::Ax(e)) => lookup_outcome(e).map(|_| None),
        Err(_) => Ok(None),
    }
}

fn attr(name: &'static str) -> AXAttribute<CFType> {
    AXAttribute::new(&CFString::from_static_string(name))
}

/// An attribute the typed `accessibility` accessors do not cover, as a plain CFType.
fn raw_attribute(el: &AXUIElement, name: &'static str) -> Option<CFType> {
    el.attribute(&attr(name)).ok()
}

/// A string no longer than [`MAX_ATTR_LEN`], or none.
pub(super) fn bounded(s: String) -> Option<String> {
    if s.len() <= MAX_ATTR_LEN {
        Some(s)
    } else {
        None
    }
}

pub(super) fn role(el: &AXUIElement) -> String {
    el.role().ok().map(|r| r.to_string()).unwrap_or_default()
}

pub(super) fn title(el: &AXUIElement) -> String {
    el.title().ok().and_then(|t| bounded(t.to_string())).unwrap_or_default()
}

pub(super) fn identifier(el: &AXUIElement) -> String {
    el.identifier().ok().and_then(|i| bounded(i.to_string())).unwrap_or_default()
}

pub(super) fn subrole(el: &AXUIElement) -> Option<String> {
    el.subrole().ok().map(|s| s.to_string())
}

/// The element's value as text: a string value as is, a number formatted.
pub(super) fn value(el: &AXUIElement) -> Option<String> {
    let v = el.value().ok()?;
    if let Some(s) = v.downcast::<CFString>() {
        return bounded(s.to_string());
    }
    let n = v.downcast::<CFNumber>()?;
    n.to_i64().map(|i| i.to_string()).or_else(|| n.to_f64().map(|f| f.to_string()))
}

pub(super) fn set_value(el: &AXUIElement, value: &str) -> bool {
    el.set_value(CFString::new(value).as_CFType()).is_ok()
}

/// Whether a read-back selection covers a field of `count` characters entirely.
pub(super) fn selection_covers_all(location: CFIndex, length: CFIndex, count: CFIndex) -> bool {
    location == 0 && length == count
}

/// Select a text field's whole contents through its selected-text range — no keystroke, so
/// no keyboard layout involved. Some apps (Electron/Chromium) accept the set and ignore it,
/// so the range is read back: true only when it now covers the whole field, else the
/// caller falls back to Cmd+A.
pub(super) fn select_all(el: &AXUIElement) -> bool {
    set_selection(el) && {
        let count = raw_attribute(el, kAXNumberOfCharactersAttribute)
            .and_then(|v| v.downcast::<CFNumber>())
            .and_then(|n| n.to_i64());
        let read = ax_value(el, kAXSelectedTextRangeAttribute, kAXValueTypeCFRange, CFRange { location: -1, length: -1 });
        matches!((count, read), (Some(n), Some(r)) if selection_covers_all(r.location, r.length, n as CFIndex))
    }
}

fn set_selection(el: &AXUIElement) -> bool {
    let Some(len) = raw_attribute(el, kAXNumberOfCharactersAttribute)
        .and_then(|v| v.downcast::<CFNumber>())
        .and_then(|n| n.to_i64())
    else {
        return false;
    };
    let range = CFRange { location: 0, length: len as CFIndex };
    // SAFETY: `range` is the CFRange `kAXValueTypeCFRange` describes; the +1 AXValue is
    // owned by the CFType wrapper.
    let value = unsafe {
        let v = AXValueCreate(kAXValueTypeCFRange, &range as *const CFRange as *const c_void);
        if v.is_null() {
            return false;
        }
        CFType::wrap_under_create_rule(v as CFTypeRef)
    };
    el.set_attribute(&attr(kAXSelectedTextRangeAttribute), value).is_ok()
}

pub(super) fn set_focused(el: &AXUIElement) -> bool {
    el.set_attribute(&AXAttribute::focused(), CFBoolean::true_value()).is_ok()
}

pub(super) fn pid(el: &AXUIElement) -> Option<u32> {
    let mut pid = 0;
    // SAFETY: `el` is a live element and `pid` a valid out-pointer.
    let err = unsafe { AXUIElementGetPid(el.as_concrete_TypeRef(), &mut pid) };
    (err == kAXErrorSuccess && pid > 0).then_some(pid as u32)
}

/// Read an AXValue attribute (position, size, range) into its C struct, starting from `init`.
fn ax_value<T>(el: &AXUIElement, name: &'static str, kind: AXValueType, init: T) -> Option<T> {
    let v = raw_attribute(el, name)?;
    // SAFETY: the type check guarantees `v` is an AXValue; `AXValueGetValue` writes a `T`
    // only when the value holds `kind`, which the callers pair with the matching struct.
    unsafe {
        if v.type_of() != AXValueGetTypeID() {
            return None;
        }
        let mut out = init;
        AXValueGetValue(v.as_CFTypeRef() as AXValueRef, kind, &mut out as *mut T as *mut c_void).then_some(out)
    }
}

/// ((x, y), (w, h)) of an element's frame, in screen coordinates.
pub(super) fn frame(el: &AXUIElement) -> Option<((i32, i32), (i32, i32))> {
    let o: CGPoint = ax_value(el, kAXPositionAttribute, kAXValueTypeCGPoint, CGPoint::default())?;
    let s: CGSize = ax_value(el, kAXSizeAttribute, kAXValueTypeCGSize, CGSize::default())?;
    Some(((o.x as i32, o.y as i32), (s.width as i32, s.height as i32)))
}

pub(super) fn centre(el: &AXUIElement) -> (i32, i32) {
    frame(el).map(|(o, s)| centre_of(o, s)).unwrap_or((0, 0))
}

/// The centre of a frame.
pub(super) fn centre_of(origin: (i32, i32), size: (i32, i32)) -> (i32, i32) {
    (origin.0 + size.0 / 2, origin.1 + size.1 / 2)
}

/// Whether an AX role is a top-level container a recorded point is relative to.
pub(super) fn is_window_role(role: &str) -> bool {
    role.contains("Window") || role.contains("Sheet") || role.contains("Drawer")
}

fn children(el: &AXUIElement) -> Vec<AXUIElement> {
    el.children().map(|cs| cs.iter().map(|c| (*c).clone()).collect()).unwrap_or_default()
}

/// The top-level windows of an application, with their titles and origins.
pub(super) fn windows_of(pid: u32) -> Vec<(AXUIElement, String, (i32, i32))> {
    let app = AXUIElement::application(pid as i32);
    let Ok(ws) = app.windows() else { return Vec::new() };
    ws.iter()
        .filter_map(|w| {
            let w: AXUIElement = (*w).clone();
            let (origin, _) = frame(&w)?;
            let t = title(&w);
            Some((w, t, origin))
        })
        .collect()
}

/// The top-level window containing `el`, as (origin, title).
pub(super) fn window_of(el: &AXUIElement) -> Option<((i32, i32), String)> {
    let mut cur = el.clone();
    for _ in 0..MAX_DEPTH {
        if is_window_role(&role(&cur)) {
            let (origin, _) = frame(&cur)?;
            return Some((origin, title(&cur)));
        }
        cur = cur.parent().ok()?;
    }
    None
}

/// Find the recorded element inside `window` by accessibility identity.
pub(super) fn find_in(window: &AXUIElement, target: &crate::model::ElementRef) -> Option<AXUIElement> {
    search::find_bounded(window.clone(), children, |el| {
        search::identity_matches(target, &role(el), || identifier(el), || title(el))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_window_roles_and_frame_centre() {
        assert!(is_window_role("AXWindow"));
        assert!(is_window_role("AXSheet"));
        assert!(is_window_role("AXDrawer"));
        assert!(!is_window_role("AXButton"));
        assert_eq!(centre_of((10, 20), (100, 50)), (60, 45));
        assert_eq!(bounded("x".repeat(MAX_ATTR_LEN)).map(|s| s.len()), Some(MAX_ATTR_LEN));
        assert_eq!(bounded("x".repeat(MAX_ATTR_LEN + 1)), None);
    }

    #[test]
    fn regression_a_missing_permission_is_an_error_not_no_element() {
        assert!(lookup_outcome(kAXErrorSuccess).unwrap());
        let e = lookup_outcome(kAXErrorAPIDisabled).unwrap_err().to_string();
        assert!(e.contains("Accessibility permission"), "{e}");
        // kAXErrorNoValue / kAXErrorCannotComplete: nothing under the point, not a failure.
        assert!(!lookup_outcome(-25212).unwrap());
        assert!(!lookup_outcome(-25204).unwrap());
        for absent in [-25202, -25205, -25206, -25213] {
            assert!(!lookup_outcome(absent).unwrap(), "{absent}");
        }
        // kAXErrorFailure and kAXErrorIllegalArgument are failures, not "no element".
        assert!(lookup_outcome(-25200).is_err());
        assert!(lookup_outcome(-25201).is_err());
        assert!(lookup_outcome(-25214).is_err());
        assert!(lookup_outcome(-1).is_err());
    }

    #[test]
    fn regression_a_selection_counts_only_when_it_covers_the_whole_field() {
        assert!(selection_covers_all(0, 12, 12));
        assert!(selection_covers_all(0, 0, 0));
        // Set "successfully" but ignored (Electron): the caret range stays.
        assert!(!selection_covers_all(5, 0, 12));
        assert!(!selection_covers_all(0, 11, 12));
        assert!(!selection_covers_all(-1, -1, 12));
    }
}
