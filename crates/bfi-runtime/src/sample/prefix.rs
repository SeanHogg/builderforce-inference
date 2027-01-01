//! [`ReplyPrefix`]: what a constrained reply says so far, as a small state. The reply is
//! read once; each vocabulary piece is then judged by reading only its own bytes.

use super::constraint::parse_literal_root;
use super::SampleParams;
use crate::json_scan::Quotes;
use crate::tools::ToolChoice;

/// The constraints of a request, advanced over the reply so far.
pub(crate) struct ReplyPrefix {
    json: Option<JsonObject>,
    tool: Option<ToolName>,
    /// `root ::= "literal"` (`Some(None)` once the reply strayed).
    literal: Option<Option<Rest>>,
}

impl ReplyPrefix {
    /// The state before any text, or `None` when nothing in `p` constrains the text (an
    /// id-union grammar is not a text constraint; unknown grammars are not enforced).
    pub(crate) fn new(p: &SampleParams) -> Option<Self> {
        let tool = ToolName::new(&p.tool_choice, &p.tool_names);
        let json = (p.json_object || tool.is_some()).then_some(JsonObject::Blank);
        let literal = p.grammar.as_deref().and_then(parse_literal_root).map(|l| Some(Rest::of(&l)));
        (json.is_some() || literal.is_some()).then_some(Self { json, tool, literal })
    }

    /// Append one generated token's piece.
    pub(crate) fn push(&mut self, piece: &str) {
        self.json = self.json.map(|j| j.advance(piece));
        if let Some(t) = &mut self.tool {
            t.push(piece);
        }
        if let Some(l) = &mut self.literal {
            *l = l.take().and_then(|rest| rest.after(piece.as_bytes()));
        }
    }

    /// Whether the reply with `piece` appended still satisfies every constraint.
    pub(super) fn allows(&self, piece: &str) -> bool {
        self.json.is_none_or(|j| !matches!(j.advance(piece), JsonObject::Broken))
            && self.tool.as_ref().is_none_or(|t| t.allows(piece))
            && self.literal.as_ref().is_none_or(|l| l.as_ref().is_some_and(|rest| rest.left().starts_with(piece.as_bytes())))
    }

    /// Whether the reply is all that was asked for: the JSON object is closed (only blanks
    /// could follow), the literal is whole. The turn ends there.
    pub(crate) fn complete(&self) -> bool {
        self.json.is_none_or(|j| matches!(j, JsonObject::Closed))
            && self.literal.as_ref().is_none_or(|l| l.as_ref().is_some_and(|rest| rest.left().is_empty()))
    }
}

/// A text the reply must spell, and how much of it it has.
struct Rest {
    text: Vec<u8>,
    at: usize,
}

impl Rest {
    fn of(text: &str) -> Self {
        Self { text: text.as_bytes().to_vec(), at: 0 }
    }

    /// What the reply still has to say.
    fn left(&self) -> &[u8] {
        &self.text[self.at..]
    }

    /// This after `said`, `None` when that is not what comes next.
    fn after(mut self, said: &[u8]) -> Option<Self> {
        self.left().starts_with(said).then(|| {
            self.at += said.len();
            self
        })
    }
}

/// Where the text stands as a prefix of one JSON object: blank, inside it, complete with
/// only whitespace after it, or not such a prefix. Brace/string scan, not a JSON parser.
#[derive(Clone, Copy)]
enum JsonObject {
    Blank,
    Open { depth: u32, quotes: Quotes },
    Closed,
    Broken,
}

impl JsonObject {
    fn advance(mut self, piece: &str) -> Self {
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::Scanned, piece.len());
        for &c in piece.as_bytes() {
            self = match self {
                Self::Blank | Self::Closed if c.is_ascii_whitespace() => self,
                Self::Blank if c == b'{' => Self::Open { depth: 1, quotes: Quotes::default() },
                Self::Open { mut depth, mut quotes } => {
                    if quotes.outside(c) {
                        match c {
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => depth -= 1,
                            _ => {}
                        }
                    }
                    if depth == 0 { Self::Closed } else { Self::Open { depth, quotes } }
                }
                _ => return Self::Broken,
            };
        }
        self
    }
}

/// The `name` of a forced tool call: it must stay on an allowed / the required name.
struct ToolName {
    scan: NameScan,
    /// `required` with no names listed: any name will do.
    any: bool,
    /// What each name the value so far is a prefix of still needs.
    rests: Vec<Rest>,
}

impl ToolName {
    /// `None` when `choice` forces no tool call.
    fn new(choice: &ToolChoice, names: &[String]) -> Option<Self> {
        let rests: Vec<Rest> = match choice {
            ToolChoice::Named(n) => vec![Rest::of(n)],
            ToolChoice::Required => names.iter().map(|n| Rest::of(n)).collect(),
            ToolChoice::None | ToolChoice::Auto => return None,
        };
        Some(Self { scan: NameScan::Key(0), any: rests.is_empty(), rests })
    }

    fn push(&mut self, piece: &str) {
        let (scan, value) = self.scan.advance(piece);
        self.scan = scan;
        self.rests = std::mem::take(&mut self.rests).into_iter().filter_map(|r| r.after(value)).collect();
    }

    fn allows(&self, piece: &str) -> bool {
        let (scan, value) = self.scan.advance(piece);
        match scan {
            NameScan::Key(_) | NameScan::AfterKey(_) => true,
            NameScan::AfterColon | NameScan::Value(_) => self.any || self.rests.iter().any(|r| r.left().starts_with(value)),
            NameScan::Complete => self.any || self.rests.iter().any(|r| r.left() == value),
            NameScan::Invalid => false,
        }
    }
}

const NAME_KEY: &[u8] = b"\"name\"";

/// Finds the value of the first `"name"` that a colon follows, wherever it is (a string's
/// content included).
#[derive(Clone, Copy)]
enum NameScan {
    /// This many bytes of [`NAME_KEY`] matched.
    Key(usize),
    /// Past the key, before its colon. Without a colon the search goes on with this many
    /// bytes matched: the key's closing quote may open the next one.
    AfterKey(usize),
    AfterColon,
    /// Inside the value (its raw bytes, escapes included, are the name).
    Value(Quotes),
    Complete,
    /// The value is not a string.
    Invalid,
}

impl NameScan {
    /// The state after `piece`, and the bytes of the name's value that are in `piece`.
    fn advance(mut self, piece: &str) -> (Self, &[u8]) {
        let bytes = piece.as_bytes();
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::Scanned, bytes.len());
        let mut value_at = 0;
        for (i, &c) in bytes.iter().enumerate() {
            self = match self {
                Self::AfterKey(_) if c.is_ascii_whitespace() => Self::AfterKey(0),
                Self::AfterKey(_) if c == b':' => Self::AfterColon,
                Self::Key(matched) | Self::AfterKey(matched) => Self::key(matched, c),
                Self::AfterColon if c.is_ascii_whitespace() => self,
                Self::AfterColon if c == b'"' => {
                    value_at = i + 1;
                    Self::Value(Quotes::opened())
                }
                Self::Value(mut quotes) => {
                    quotes.outside(c);
                    if !quotes.in_string() {
                        return (Self::Complete, &bytes[value_at..i]);
                    }
                    Self::Value(quotes)
                }
                Self::AfterColon | Self::Invalid => return (Self::Invalid, &[]),
                Self::Complete => return (self, &[]),
            };
        }
        let value = if matches!(self, Self::Value(_)) { &bytes[value_at..] } else { &[] };
        (self, value)
    }

    fn key(matched: usize, c: u8) -> Self {
        if c != NAME_KEY[matched] {
            Self::Key(usize::from(c == NAME_KEY[0]))
        } else if matched + 1 == NAME_KEY.len() {
            Self::AfterKey(1)
        } else {
            Self::Key(matched + 1)
        }
    }
}
