//! [`Holdback`]: how much of a growing reply can be streamed now, keeping back what may
//! still turn into a tool call or a stop string.

use super::stream_text::StreamText;
use super::turn::partial_marker_suffix;
use crate::tools::{FENCE, TOOL_CALL_OPEN};

/// Where the search of the reply got to, so each token searches only what it added.
#[derive(Debug, Default)]
pub(super) struct Holdback {
    /// Settled bytes known to be leading whitespace.
    blank: usize,
    /// No [`TOOL_CALL_OPEN`] starts and ends before this byte.
    searched: usize,
    /// Where the first [`TOOL_CALL_OPEN`] starts.
    tool_open: Option<usize>,
}

impl Holdback {
    /// Byte length of `text` that is safe to stream now. `finished`: no token follows, so
    /// nothing is kept back for one.
    pub(super) fn streamable_end(&mut self, text: &StreamText, stop: &[String], tools_on: bool, finished: bool) -> usize {
        let settled = text.stable_len();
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
            markers.push(TOOL_CALL_OPEN);
        }
        end -= partial_marker_suffix(&text[..end], &markers);
        // A trailing U+FFFD is usually half a multi-byte character; the next token completes it.
        while text[..end].ends_with('\u{FFFD}') {
            end -= '\u{FFFD}'.len_utf8();
        }
        end
    }

    /// `text.find(TOOL_CALL_OPEN)`. A stop string may have cut the text since the last
    /// call, through a marker already found.
    fn find_tool_open(&mut self, text: &str, settled: usize) -> Option<usize> {
        if self.tool_open.is_none() {
            let from = text.floor_char_boundary(self.searched.saturating_sub(TOOL_CALL_OPEN.len() - 1));
            #[cfg(test)]
            crate::test_work::add(crate::test_work::Work::Scanned, text.len() - from);
            self.tool_open = text[from..].find(TOOL_CALL_OPEN).map(|at| from + at);
            self.searched = settled;
        }
        self.tool_open.filter(|at| at + TOOL_CALL_OPEN.len() <= text.len())
    }
}

#[cfg(test)]
#[path = "holdback_tests.rs"]
mod tests;
