//! [`ReplyPrefix`]: what a constrained reply says so far, as a small state. The reply is
//! read once; each vocabulary piece is then judged by reading only its own bytes.

use super::constraint::parse_literal_root;
use super::SampleParams;
use crate::json_scan::Quotes;
use crate::tools::ToolChoice;

/// The constraints of a request, advanced over the reply so far.
pub(super) struct ReplyPrefix<'p> {
    json: Option<JsonObject>,
    tool: Option<ToolName<'p>>,
    literal: Option<Literal<'p>>,
}

impl<'p> ReplyPrefix<'p> {
    /// The state before any text, or `None` when nothing in `p` constrains the text (an
    /// id-union grammar is not a text constraint; unknown grammars are not enforced).
    pub(super) fn new(p: &'p SampleParams) -> Option<Self> {
        let tool = ToolName::new(&p.tool_choice, &p.tool_names);
        let json = (p.json_object || tool.is_some()).then_some(JsonObject::Blank);
        let literal = p.grammar.as_deref().and_then(parse_literal_root).map(|l| Literal(Some(l)));
        (json.is_some() || literal.is_some()).then_some(Self { json, tool, literal })
    }

    /// Append one generated token's piece.
    pub(super) fn push(&mut self, piece: &str) {
        self.json = self.json.map(|j| j.advance(piece));
        if let Some(t) = &mut self.tool {
            t.push(piece);
        }
        if let Some(l) = &mut self.literal {
            l.0 = l.0.and_then(|rest| rest.strip_prefix(piece));
        }
    }

    /// Whether the reply with `piece` appended still satisfies every constraint.
    pub(super) fn allows(&self, piece: &str) -> bool {
        self.json.is_none_or(|j| !matches!(j.advance(piece), JsonObject::Broken))
            && self.tool.as_ref().is_none_or(|t| t.allows(piece))
            && self.literal.as_ref().is_none_or(|l| l.0.is_some_and(|rest| rest.starts_with(piece)))
    }
}

/// `root ::= "literal"`: what is left of the literal (`None` once the reply strayed).
struct Literal<'p>(Option<&'p str>);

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
struct ToolName<'p> {
    scan: NameScan,
    /// `required` with no names listed: any name will do.
    any: bool,
    /// What each name the value so far is a prefix of still needs.
    rests: Vec<&'p [u8]>,
}

impl<'p> ToolName<'p> {
    /// `None` when `choice` forces no tool call.
    fn new(choice: &'p ToolChoice, names: &'p [String]) -> Option<Self> {
        let rests: Vec<&[u8]> = match choice {
            ToolChoice::Named(n) => vec![n.as_bytes()],
            ToolChoice::Required => names.iter().map(String::as_bytes).collect(),
            ToolChoice::None | ToolChoice::Auto => return None,
        };
        Some(Self { scan: NameScan::Key(0), any: rests.is_empty(), rests })
    }

    fn push(&mut self, piece: &str) {
        let (scan, value) = self.scan.advance(piece);
        self.scan = scan;
        self.rests = self.rests.iter().filter_map(|r| r.strip_prefix(value)).collect();
    }

    fn allows(&self, piece: &str) -> bool {
        let (scan, value) = self.scan.advance(piece);
        match scan {
            NameScan::Key(_) | NameScan::AfterKey(_) => true,
            NameScan::AfterColon | NameScan::Value(_) => self.any || self.rests.iter().any(|r| r.starts_with(value)),
            NameScan::Complete => self.any || self.rests.contains(&value),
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
