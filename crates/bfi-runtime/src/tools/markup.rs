//! Tool calls in the tags a model was trained to write them in: one [`Markup`] for each kind
//! of block, with the reader of what is inside.
//!
//! - `<tool_call>{"name":…,"arguments":{…}}</tool_call>`: Qwen and others.
//! - `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>…</tool_call>`: GLM, with or
//!   without line ends between the tags. A value is JSON, or text as it is.
//! - `<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{…}<｜tool▁call▁end｜>`: DeepSeek V3.1.
//! - `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME`, then the arguments on lines of their
//!   own in a JSON fence, and `<｜tool▁call▁end｜>`: DeepSeek V3 and R1.
//!
//! The last three are calls only of a tool the request has: prose may name the tags.

use std::ops::Range;

use serde_json::{Map, Value};

use super::cursor::{Cursor, Stop};
use super::parse::{call_from_obj, FENCE, JSON_FENCE};
use super::{OfferedTools, ParsedToolCall};

/// Opens a tool call in the XML form. One kind of several: [`openings`] has them all.
pub(crate) const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const KEY: [&str; 2] = ["<arg_key>", "</arg_key>"];
const VALUE: [&str; 2] = ["<arg_value>", "</arg_value>"];

const DEEPSEEK_SEPARATOR: &str = "<｜tool▁sep｜>";
const DEEPSEEK_CLOSE: &str = "<｜tool▁call▁end｜>";

/// A block read to its closing tag: the call in it, if it is one, numbered as given.
type Read = Result<Option<ParsedToolCall>, Stop>;

/// One kind of block. Its tags have one `>`, their last character, by which [`first_tag`]
/// finds them.
struct Markup {
    /// Written once before the blocks of a reply, by a model that has such a tag.
    group: Option<&'static str>,
    open: &'static str,
    close: &'static str,
    read: fn(&mut Cursor<'_>, &OfferedTools, usize) -> Read,
}

static MARKUPS: [Markup; 2] = [
    Markup { group: None, open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE, read: read_tool_call },
    Markup { group: Some("<｜tool▁calls▁begin｜>"), open: "<｜tool▁call▁begin｜>", close: DEEPSEEK_CLOSE, read: read_deepseek },
];

/// The blocks of a text.
#[derive(Debug, Default)]
pub(super) struct Blocks {
    pub(super) calls: Vec<ParsedToolCall>,
    /// Where the arguments of blocks are, whether or not the block is a call.
    arguments: Vec<Range<usize>>,
}

impl Blocks {
    /// Reads `text` from the left. A tag inside a block is part of that block, and one that is
    /// not closed yet goes on to the end of the text.
    pub(super) fn read(text: &str, tools: &OfferedTools) -> Self {
        let mut blocks = Self::default();
        let mut from = 0;
        while let Some(open) = first_tag(text, from, MARKUPS.iter().map(|kind| kind.open)) {
            let Some(kind) = MARKUPS.iter().find(|kind| kind.open == &text[open.clone()]) else {
                break;
            };
            let mut block = Cursor::new(&text[open.end..]);
            let read = (kind.read)(&mut block, tools, blocks.calls.len());
            from = if matches!(read, Err(Stop::Cut)) { text.len() } else { text.len() - block.left() };
            if let Some(left) = block.arguments_left() {
                blocks.arguments.push(text.len() - left..from);
            }
            blocks.calls.extend(read.ok().flatten());
        }
        blocks
    }

    /// Whether the byte at `at` is in the arguments of a block. An object there is an
    /// argument, whatever its fields are called.
    pub(super) fn in_arguments(&self, at: usize) -> bool {
        self.arguments.iter().any(|range| range.contains(&at))
    }
}

/// Every tag that tool calls begin with, of every kind: from the first one on, a reply is
/// never streamed as text.
pub(crate) fn openings() -> impl Iterator<Item = &'static str> + Clone {
    MARKUPS.iter().flat_map(|kind| kind.group.into_iter().chain([kind.open]))
}

/// Where the first of [`openings`] to end in the part of `text` from `from` on is.
pub(crate) fn first_opening(text: &str, from: usize) -> Option<Range<usize>> {
    first_tag(text, from, openings())
}

/// Whether the closing tag of any kind of block ends in the part of `text` from `from` on.
pub(super) fn closes(text: &str, from: usize) -> bool {
    first_tag(text, from, MARKUPS.iter().map(|kind| kind.close)).is_some()
}

/// Where the first of `tags` to end in the part of `text` from `from` on is. Only that part
/// is searched, for the `>` a tag ends in, though the tag may start before it.
fn first_tag(text: &str, from: usize, tags: impl Iterator<Item = &'static str> + Clone) -> Option<Range<usize>> {
    text[from..].match_indices('>').find_map(|(at, _)| {
        let end = from + at + 1;
        let tag = tags.clone().find(|tag| text[..end].ends_with(*tag))?;
        Some(end - tag.len()..end)
    })
}

/// A call as JSON, or a name and then each argument as a key and a value in tags.
fn read_tool_call(block: &mut Cursor<'_>, tools: &OfferedTools, number: usize) -> Read {
    let name = block.name()?;
    if name.is_empty() && block.at("{")? {
        let call = serde_json::from_str::<Value>(block.until(TOOL_CALL_CLOSE)?.trim());
        return Ok(call.ok().and_then(|call| call_from_obj(&call, number)));
    }
    let mut arguments = Map::new();
    while block.takes(KEY[0])? {
        block.start_arguments();
        // No key has a `<`: prose may name the opening tag alone, and a real call may follow.
        let key = block.until_tag(KEY[1])?.trim();
        block.expect(VALUE[0])?;
        let value = argument(block.until(VALUE[1])?, tools.may_be_string(name, key));
        arguments.insert(key.to_string(), value);
    }
    block.expect(TOOL_CALL_CLOSE)?;
    Ok(tools.has(name).then(|| ParsedToolCall::numbered(number, name, Value::Object(arguments).to_string())))
}

/// The value of an argument. A template writes a string as it is and all else as JSON, so
/// where no string is allowed, what reads as JSON is that, unless a number would lose digits.
fn argument(text: &str, may_be_string: bool) -> Value {
    if may_be_string {
        return Value::from(text);
    }
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Number(number)) if number.to_string() != text.trim() => Value::from(text),
        Ok(Value::String(_)) | Err(_) => Value::from(text),
        Ok(value) => value,
    }
}

/// The name of a tool, or the type of the call and then the name, and the arguments as JSON,
/// which stay as they were written. No arguments at all are none.
fn read_deepseek(block: &mut Cursor<'_>, tools: &OfferedTools, number: usize) -> Read {
    let before = block.name()?;
    block.expect(DEEPSEEK_SEPARATOR)?;
    block.start_arguments();
    let name = if block.at("{")? || block.at(DEEPSEEK_CLOSE)? { before } else { block.name()? };
    let fenced = block.takes(JSON_FENCE)? || block.takes(FENCE)?;
    let arguments = if block.at(DEEPSEEK_CLOSE)? { "{}" } else { block.object()? };
    if fenced {
        block.takes(FENCE)?;
    }
    block.expect(DEEPSEEK_CLOSE)?;
    let is_call = tools.has(name) && serde_json::from_str::<Map<String, Value>>(arguments).is_ok();
    Ok(is_call.then(|| ParsedToolCall::numbered(number, name, arguments.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tag_ends_in_the_character_it_is_found_by() {
        for tag in openings() {
            assert!(tag.ends_with('>') && tag.matches(['<', '>']).count() == 2 && tag.starts_with('<'), "{tag}");
            assert_eq!(first_opening(tag, tag.len() - 1), Some(0..tag.len()), "{tag}");
            assert_eq!(first_opening(&tag[..tag.len() - 1], 0), None, "{tag}");
        }
        for kind in &MARKUPS {
            assert!(kind.close.ends_with('>') && kind.close.matches('>').count() == 1, "{}", kind.close);
            assert!(closes(kind.close, 0) && closes(kind.close, kind.close.len() - 1), "{}", kind.close);
            assert!(!closes(kind.open, 0) && !closes(&format!("{} ", kind.close), kind.close.len()));
        }
    }

    #[test]
    fn an_argument_is_json_only_where_no_string_is_allowed_and_loses_nothing() {
        let texts = ["5", "-1.5", "true", "null", "[1, 2]", "{\"b\": 1, \"a\": 2}", "a b", " x\n", "\"q\"", "007", "", "123456789012345678901234567890"];
        let read: Vec<String> = texts.iter().map(|text| argument(text, false).to_string()).collect();
        let expected = [
            "5", "-1.5", "true", "null", "[1,2]", "{\"a\":2,\"b\":1}", "\"a b\"", "\" x\\n\"", "\"\\\"q\\\"\"", "\"007\"", "\"\"",
            "\"123456789012345678901234567890\"",
        ];
        assert_eq!(read, expected);
        for text in texts {
            assert_eq!(argument(text, true), Value::from(text));
        }
    }
}
