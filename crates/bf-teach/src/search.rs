//! Finding a recorded element again, platform-neutral: the identity rule a recorded
//! [`ElementRef`] matches by, and the bounded breadth-first walk every platform searches a
//! window with. Each platform supplies only how to read an element's attributes and list
//! its children (UI Automation on Windows, the Accessibility API on macOS).

use crate::model::ElementRef;
use std::collections::VecDeque;

/// How far a search walks a window's tree before giving up — large apps have tens of
/// thousands of nodes, and a replay step should fail over to the recorded position well
/// before a full walk.
pub const MAX_NODES: usize = 6000;

/// Whether an element is the one `target` recorded: the same control type when the target
/// recorded one (an element whose type is empty or unreadable then does not match — a
/// name-only target must not land on a same-named label instead of its button), then its
/// automation id when one was recorded, else its name. `id` and `name` are read lazily — on
/// a 6000-node walk each attribute is a cross-process call.
pub fn identity_matches(
    target: &ElementRef,
    control_type: &str,
    id: impl FnOnce() -> String,
    name: impl FnOnce() -> String,
) -> bool {
    if !target.control_type.is_empty() && control_type != target.control_type {
        return false;
    }
    if !target.automation_id.is_empty() {
        id() == target.automation_id
    } else {
        !target.name.is_empty() && name() == target.name
    }
}

/// Breadth-first search from `root` (itself included) for the first node `matches` accepts,
/// visiting at most [`MAX_NODES`] descendants. `children` may be lazy: a match ends the walk
/// before the rest of its siblings are read.
pub fn find_bounded<N, I>(root: N, mut children: impl FnMut(&N) -> I, mut matches: impl FnMut(&N) -> bool) -> Option<N>
where
    N: Clone,
    I: IntoIterator<Item = N>,
{
    if matches(&root) {
        return Some(root);
    }
    let mut queue = VecDeque::from([root]);
    let mut seen = 0usize;
    while let Some(node) = queue.pop_front() {
        for c in children(&node) {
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

    fn target(id: &str, name: &str, control_type: &str) -> ElementRef {
        ElementRef { automation_id: id.into(), name: name.into(), control_type: control_type.into(), ..Default::default() }
    }

    #[test]
    fn regression_identity_prefers_the_id_and_checks_the_control_type() {
        let t = target("save", "Save", "Button");
        assert!(identity_matches(&t, "Button", || "save".into(), || "Other".into()));
        assert!(!identity_matches(&t, "Button", || "other".into(), || "Save".into()));
        assert!(!identity_matches(&t, "Edit", || "save".into(), || "Save".into()));
        // The target recorded a type: an element exposing none does not match.
        assert!(!identity_matches(&t, "", || "save".into(), || "Save".into()));
        // The target recorded none: any element type matches by id / name.
        let untyped = target("", "Save", "");
        assert!(identity_matches(&untyped, "Text", || String::new(), || "Save".into()));
        assert!(identity_matches(&untyped, "", || String::new(), || "Save".into()));
        // A name-only target finds its Button, not the same-named Text label.
        let by_name = target("", "Save", "Button");
        assert!(!identity_matches(&by_name, "Text", || String::new(), || "Save".into()));
        assert!(identity_matches(&by_name, "Button", || unreachable!("id is not read without a recorded id"), || "Save".into()));
        assert!(!identity_matches(&ElementRef::default(), "Button", || String::new(), || String::new()));
    }

    #[test]
    fn regression_find_bounded_is_breadth_first_and_bounded() {
        // A tree of ints: node n has children 10n+1 and 10n+2, up to depth 3.
        let kids = |n: &u32| if *n < 100 { vec![n * 10 + 1, n * 10 + 2] } else { vec![] };
        assert_eq!(find_bounded(0u32, kids, |n| *n == 0), Some(0));
        assert_eq!(find_bounded(1u32, kids, |n| *n == 112), Some(112));
        // Breadth-first: the shallower of two matches wins.
        assert_eq!(find_bounded(1u32, kids, |n| *n == 12 || *n == 111), Some(12));
        assert_eq!(find_bounded(1u32, kids, |_| false), None);
        // An unbounded tree stops after MAX_NODES descendants.
        let mut visited = 0usize;
        let found = find_bounded(0u64, |n| vec![n + 1, n + 2], |_| {
            visited += 1;
            false
        });
        assert_eq!(found, None);
        assert_eq!(visited, MAX_NODES + 1);
    }

    #[test]
    fn regression_find_bounded_stops_reading_siblings_at_a_match() {
        let read = &std::cell::Cell::new(0usize);
        let found = find_bounded(0u32, move |_| (1..=5u32).inspect(move |_| read.set(read.get() + 1)), |n| *n == 2);
        assert_eq!(found, Some(2));
        assert_eq!(read.get(), 2);
    }
}
