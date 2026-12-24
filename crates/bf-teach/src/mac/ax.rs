//! The Accessibility (AX) half of the macOS platform: permission, element lookup, the
//! attributes a recorded step needs, and the bounded search replay uses — the macOS
//! counterpart of `win/uia.rs`.
//!
//! The `accessibility` 0.2 crate wraps the typed attributes (role, title, children…); the
//! ones it does not (the element under a point, the focused element, the pid, position and
//! size) go straight to `accessibility-sys`.

use accessibility::{AXAttribute, AXUIElement, AXUIElementAttributes};
use accessibility_sys::{
    kAXFocusedUIElementAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXTrustedCheckOptionPrompt,
    kAXValueTypeCGPoint, kAXValueTypeCGSize, AXIsProcessTrustedWithOptions, AXUIElementCopyElementAtPosition,
    AXUIElementGetPid, AXUIElementRef, AXValueGetTypeID, AXValueGetValue, AXValueRef, AXValueType,
};
use anyhow::{bail, Result};
use core_foundation::base::{CFType, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::CFString;
use core_graphics::geometry::{CGPoint, CGSize};
use std::collections::VecDeque;
use std::ffi::c_void;

/// The maximum attribute string length, so a walk does not copy megabytes from one
/// broken node.
const MAX_ATTR_LEN: usize = 4096;
/// How far a search walks a window's tree before giving up — large apps have tens of
/// thousands of nodes, and a replay step should fail over to the recorded position well
/// before a full walk.
const MAX_NODES: usize = 6000;
/// How many parents `window_of` climbs before giving up on a detached element.
const MAX_DEPTH: usize = 64;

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
        bail!("Synapse needs Accessibility permission (System Settings → Privacy & Security → Accessibility); grant it and try again")
    }
}

/// The element under a screen point.
pub(super) fn element_at(x: i32, y: i32) -> Option<AXUIElement> {
    let sys = AXUIElement::system_wide();
    let mut out: AXUIElementRef = std::ptr::null_mut();
    // SAFETY: `sys` is a live system-wide element and `out` a valid out-pointer; on success
    // the framework hands back a +1 reference, which `wrap_under_create_rule` owns.
    let err = unsafe { AXUIElementCopyElementAtPosition(sys.as_concrete_TypeRef(), x as f32, y as f32, &mut out) };
    if err != 0 || out.is_null() {
        return None;
    }
    Some(unsafe { AXUIElement::wrap_under_create_rule(out) })
}

/// The element with keyboard focus, system-wide.
pub(super) fn focused() -> Option<AXUIElement> {
    let sys = AXUIElement::system_wide();
    raw_attribute(&sys, kAXFocusedUIElementAttribute)?.downcast_into::<AXUIElement>()
}

/// An attribute the typed `accessibility` accessors do not cover, as a plain CFType.
fn raw_attribute(el: &AXUIElement, name: &'static str) -> Option<CFType> {
    el.attribute(&AXAttribute::new(&CFString::from_static_string(name))).ok()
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

pub(super) fn set_focused(el: &AXUIElement) -> bool {
    el.set_attribute(&AXAttribute::focused(), CFBoolean::true_value()).is_ok()
}

pub(super) fn pid(el: &AXUIElement) -> Option<u32> {
    let mut pid = 0;
    // SAFETY: `el` is a live element and `pid` a valid out-pointer.
    let err = unsafe { AXUIElementGetPid(el.as_concrete_TypeRef(), &mut pid) };
    (err == 0 && pid > 0).then_some(pid as u32)
}

/// Read an AXValue attribute (position, size) into its C struct.
fn ax_value<T: Default>(el: &AXUIElement, name: &'static str, kind: AXValueType) -> Option<T> {
    let v = raw_attribute(el, name)?;
    // SAFETY: the type check guarantees `v` is an AXValue; `AXValueGetValue` writes a `T`
    // only when the value holds `kind`, which the callers pair with the matching struct.
    unsafe {
        if v.type_of() != AXValueGetTypeID() {
            return None;
        }
        let mut out = T::default();
        AXValueGetValue(v.as_CFTypeRef() as AXValueRef, kind, &mut out as *mut T as *mut c_void).then_some(out)
    }
}

/// ((x, y), (w, h)) of an element's frame, in screen coordinates.
pub(super) fn frame(el: &AXUIElement) -> Option<((i32, i32), (i32, i32))> {
    let o: CGPoint = ax_value(el, kAXPositionAttribute, kAXValueTypeCGPoint)?;
    let s: CGSize = ax_value(el, kAXSizeAttribute, kAXValueTypeCGSize)?;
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

/// Whether an element's identity matches a recorded step's target. Pure, so the matching
/// rule is testable without a desktop.
pub(super) fn identity_matches(role: &str, identifier: &str, title: &str, target: &crate::model::ElementRef) -> bool {
    if !role.is_empty() && !target.control_type.is_empty() && role != target.control_type {
        return false;
    }
    if !target.automation_id.is_empty() {
        identifier == target.automation_id
    } else {
        !target.name.is_empty() && title == target.name
    }
}

/// Find the recorded element inside `window` by accessibility identity, breadth-first and
/// bounded.
pub(super) fn find_in(window: &AXUIElement, target: &crate::model::ElementRef) -> Option<AXUIElement> {
    let matches = |el: &AXUIElement| identity_matches(&role(el), &identifier(el), &title(el), target);
    if matches(window) {
        return Some(window.clone());
    }
    let mut queue = VecDeque::from([window.clone()]);
    let mut seen = 0usize;
    while let Some(node) = queue.pop_front() {
        let Ok(children) = node.children() else { continue };
        for c in children.iter() {
            let c: AXUIElement = (*c).clone();
            seen += 1;
            if seen > MAX_NODES {
                return None;
            }
            if matches(&c) {
                return Some(c);
            }
            queue.push_back(c);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ElementRef;

    #[test]
    fn regression_identity_prefers_the_identifier_and_checks_the_role() {
        let target = ElementRef {
            automation_id: "save".into(),
            name: "Save".into(),
            control_type: "AXButton".into(),
            ..Default::default()
        };
        assert!(identity_matches("AXButton", "save", "Other title", &target));
        assert!(!identity_matches("AXButton", "other", "Save", &target));
        assert!(!identity_matches("AXTextField", "save", "Save", &target));
        // An element exposing no role is not ruled out by it.
        assert!(identity_matches("", "save", "", &target));
        let by_title = ElementRef { name: "Save".into(), ..Default::default() };
        assert!(identity_matches("AXButton", "", "Save", &by_title));
        assert!(!identity_matches("AXButton", "", "", &ElementRef::default()));
    }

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
}
