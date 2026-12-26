//! What goes wrong again and again is printed once.

use std::sync::Mutex;

#[derive(Default)]
pub(super) struct Complaint(Mutex<Option<String>>);

impl Complaint {
    /// Print `now`, unless it is what was said last. `None`: all is well again. Returns
    /// whether it was printed.
    pub(super) fn say(&self, now: Option<String>) -> bool {
        let mut last = self.0.lock().unwrap();
        let new = now.as_ref().filter(|now| last.as_ref() != Some(now)).inspect(|now| eprintln!("bf-index: {now}")).is_some();
        *last = now;
        new
    }

    pub(super) fn stands(&self) -> bool {
        self.0.lock().unwrap().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complaint_is_printed_once_until_it_changes_or_is_settled() {
        let complaint = Complaint::default();
        let said = [Some("a"), Some("a"), Some("b"), None, Some("b")].map(|c| complaint.say(c.map(String::from)));
        assert_eq!(said, [true, false, true, false, true]);
        assert!(complaint.stands());
    }
}
