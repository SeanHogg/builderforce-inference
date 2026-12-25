//! [`ToolCallWatch`]: when a growing reply is worth parsing for a tool call.
//!
//! [`parse_tool_calls`] reads the whole reply, so running it at every token costs the
//! reply's length each time. The watch runs it only at a token that can turn "not a call"
//! into "a call", and reads just the new text to know that.
//!
//! Why no completing token is missed. Let the previous text not be a call, the new one be
//! one, `old` the settled text the token left untouched and `new` what follows it. The
//! parser accepts in one of three ways:
//!
//! - **XML**: some `</tool_call>` ends a block. Were they all in `old`, the previous text
//!   had the same blocks and was a call; so one ends in `new` (`closes_tag`).
//! - **First object** (`{…}` anywhere): the object is the same from the moment its last
//!   brace arrives. If that is in `new`, `closes_object`. If it is in `old`, the previous
//!   text had it too and was refused only because, whole, it was valid JSON that is not a
//!   call. Whole valid JSON around an object that is a call is an array (as an object it
//!   would be the call itself; inside a JSON string its quotes are escaped, so it does
//!   not parse), e.g. `[[{"name":"f"}]]`. That array ends `old`, and `new` is not blank,
//!   or nothing changed (`resumes`).
//! - **Whole text** is JSON, without its fences: an object closes where the first object
//!   does (the case above). An array ends in `]`, perhaps followed by a fence. Either
//!   character may be in `new`; if neither is, `new` is blank and the parser trims it. The
//!   previous text then differs only if it ended in the U+FFFD of an incomplete
//!   character that turned out to be a space such as U+3000 (`resumes`).

use super::parse::{open_fence, parse_tool_calls, JSON_FENCE, TOOL_CALL_CLOSE};
use super::ParsedToolCall;
use crate::json_scan::FirstObject;
use crate::openai::stream_text::StreamText;

/// Follows one reply from its first token.
#[derive(Debug, Default)]
pub(crate) struct ToolCallWatch {
    object: FirstObject,
    lead: Lead,
    /// The last character of the settled text that is not whitespace.
    last: Option<char>,
    /// The text ends in the placeholder of an incomplete character.
    incomplete: bool,
}

/// What the text starts with, after whitespace and an opening fence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Lead {
    #[default]
    Unknown,
    Array,
    Other,
}

impl Lead {
    fn of(text: &str) -> Self {
        let text = text.trim();
        if JSON_FENCE.starts_with(text) {
            return Self::Unknown;
        }
        match open_fence(text).chars().next() {
            None => Self::Unknown,
            Some('[') => Self::Array,
            Some(_) => Self::Other,
        }
    }
}

impl ToolCallWatch {
    /// The tool calls in `text`, whose last [`StreamText::push`] returned `changed_from`:
    /// what [`parse_tool_calls`] returns for it, provided this was called at every push and
    /// has returned `None` so far.
    pub(crate) fn poll(&mut self, text: &StreamText, changed_from: usize) -> Option<Vec<ParsedToolCall>> {
        if self.may_complete(text, changed_from) {
            #[cfg(test)]
            crate::test_work::add(crate::test_work::Work::Scanned, text.as_str().len());
            parse_tool_calls(text.as_str())
        } else {
            None
        }
    }

    fn may_complete(&mut self, text: &StreamText, changed_from: usize) -> bool {
        let (all, stable) = (text.as_str(), text.stable_len());
        let (new, settled) = (&all[changed_from..], &all[changed_from..stable]);

        let closes_object = self.object.close_in(settled.as_bytes()).is_some();

        let tag_from = all.floor_char_boundary(changed_from.saturating_sub(TOOL_CALL_CLOSE.len() - 1));
        let closes_tag = all[tag_from..].contains(TOOL_CALL_CLOSE);
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::Scanned, all.len() - tag_from);

        let last_settled = settled.trim_end().chars().next_back();
        if self.lead == Lead::Unknown && last_settled.is_some() {
            self.lead = Lead::of(&all[..stable]);
        }
        let resumes = matches!(self.last, Some(']' | '`')) && (self.incomplete || !new.trim_start().is_empty());
        let closes_array = self.lead == Lead::Array && (resumes || new.contains([']', '`']));

        self.last = last_settled.or(self.last);
        self.incomplete = stable < all.len();
        closes_object || closes_tag || closes_array
    }
}
