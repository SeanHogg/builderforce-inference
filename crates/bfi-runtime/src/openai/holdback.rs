//! [`Holdback`]: how much of a growing reply can be streamed now, keeping back what may
//! still turn into a tool call or a stop string.

use std::ops::Range;

use super::stream_text::StreamText;
use super::turn::partial_marker_suffix;
use crate::tools::{first_opening, openings, FENCE};

const HALF_CHARACTER: char = '\u{FFFD}';

/// Where the search of the reply got to, so each token searches only what it added.
#[derive(Debug, Default)]
pub(super) struct Holdback {
    /// Settled bytes known to be leading whitespace.
    blank: usize,
    /// No tag of [`openings`] ends before this byte.
    searched: usize,
    /// The first tag of [`openings`].
    tool_open: Option<Range<usize>>,
}

impl Holdback {
    /// Byte length of `text` that is safe to stream now. `finished`: no token follows, so
    /// nothing is kept back for one.
    pub(super) fn streamable_end(&mut self, text: &StreamText, stop: &[String], tools_on: bool, finished: bool) -> usize {
        let (settled, pending) = (text.stable_len(), text.pending());
        let text = text.as_str();
        let mut end = text.len();
        if tools_on {
            let t = text[self.blank.min(end)..].trim_start();
            let lead = end - t.len();
            self.blank = lead.min(settled);
            // A reply that may still turn into a JSON / fenced tool call is held whole.
            if t.is_empty() || t.starts_with('{') || t.starts_with(FENCE) || FENCE.starts_with(t) {
                return lead;
            }
            if let Some(at) = self.find_tool_open(text, settled) {
                end = at;
            }
        }
        if finished {
            return end;
        }
        let mut markers: Vec<&str> = stop.iter().map(String::as_str).collect();
        if tools_on {
            // Not `extend`: the tags are `&'static`, and it would ask the same of `stop`.
            for tag in openings() {
                markers.push(tag);
            }
        }
        end -= partial_marker_suffix(&text[..end], &markers);
        // A trailing U+FFFD is usually half a multi-byte character; the next token completes it.
        let whole = text[..end].trim_end_matches(HALF_CHARACTER).len();
        if tools_on && !pending.is_empty() {
            return whole.min(settled - opening_before_half(&text[..settled], pending));
        }
        whole
    }

    /// Where the first tag of [`openings`] in `text` starts. A stop string may have cut the
    /// text since the last call, through a tag already found.
    fn find_tool_open(&mut self, text: &str, settled: usize) -> Option<usize> {
        if self.tool_open.is_none() {
            let from = text.floor_char_boundary(self.searched);
            #[cfg(test)]
            crate::test_work::add(crate::test_work::Work::Scanned, text.len() - from);
            self.tool_open = first_opening(text, from);
            self.searched = settled;
        }
        self.tool_open.as_ref().filter(|tag| tag.end <= text.len()).map(|tag| tag.start)
    }
}

/// Bytes at the end of `text` that begin a tag which goes on with `pending`, the part of a
/// character that follows.
fn opening_before_half(text: &str, pending: &[u8]) -> usize {
    openings()
        .flat_map(|tag| tag.char_indices().skip(1).map(move |(at, _)| tag.split_at(at)))
        .filter(|(start, rest)| rest.as_bytes().starts_with(pending) && text.ends_with(*start))
        .map(|(start, _)| start.len())
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "holdback_tests.rs"]
mod tests;
