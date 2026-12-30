//! [`Cursor`]: reads the inside of a tagged block from the left, once, also where the text
//! has only a part of it.

use crate::json_scan::FirstObject;

/// Why a block was not read to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stop {
    /// The text ends first: with more of it, this may still be a block.
    Cut,
    /// It goes on in a way no block does, from where the cursor is.
    Broken,
}

pub(super) struct Cursor<'a> {
    rest: &'a str,
    /// Bytes from the start of the arguments to the end of the text.
    arguments: Option<usize>,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(rest: &'a str) -> Self {
        Self { rest, arguments: None }
    }

    /// Bytes not read yet.
    pub(super) fn left(&self) -> usize {
        self.rest.len()
    }

    /// Bytes from the start of the arguments to the end of the text, once they started.
    pub(super) fn arguments_left(&self) -> Option<usize> {
        self.arguments
    }

    /// From here on, what is read is arguments.
    pub(super) fn start_arguments(&mut self) {
        self.arguments.get_or_insert(self.rest.len());
    }

    /// Whether `tag` is next, after whitespace.
    pub(super) fn at(&mut self, tag: &str) -> Result<bool, Stop> {
        self.rest = self.rest.trim_start();
        // A U+FFFD at the end stands for a character the text has only a part of.
        let known = self.rest.trim_end_matches('\u{FFFD}');
        if known.len() < tag.len() && tag.starts_with(known) {
            return Err(Stop::Cut);
        }
        Ok(self.rest.starts_with(tag))
    }

    /// Reads `tag` where it is next, after whitespace.
    pub(super) fn takes(&mut self, tag: &str) -> Result<bool, Stop> {
        let at = self.at(tag)?;
        if at {
            self.rest = &self.rest[tag.len()..];
        }
        Ok(at)
    }

    /// Reads `tag`, which has to be next, after whitespace.
    pub(super) fn expect(&mut self, tag: &str) -> Result<(), Stop> {
        if self.takes(tag)? { Ok(()) } else { Err(Stop::Broken) }
    }

    /// Reads up to the first `close` and past it: the text before it, as it is.
    pub(super) fn until(&mut self, close: &str) -> Result<&'a str, Stop> {
        let (inside, rest) = self.rest.split_once(close).ok_or(Stop::Cut)?;
        self.rest = rest;
        Ok(inside)
    }

    /// Reads text that has no `<` up to `close`, a tag, and past it: the text before it, as it
    /// is. Another `<` breaks the block there, so what follows it is read for itself.
    pub(super) fn until_tag(&mut self, close: &str) -> Result<&'a str, Stop> {
        let (inside, rest) = self.rest.split_at(self.rest.find('<').ok_or(Stop::Cut)?);
        self.rest = rest;
        self.expect(close)?;
        Ok(inside)
    }

    /// Reads up to a character that ends the name of a tool: the trimmed text before it.
    pub(super) fn name(&mut self) -> Result<&'a str, Stop> {
        self.rest = self.rest.trim_start();
        let (name, rest) = self.rest.split_at(self.rest.find(['<', '{', '`', '\n']).ok_or(Stop::Cut)?);
        self.rest = rest;
        Ok(name.trim_end())
    }

    /// Reads the JSON object that has to be next, after whitespace, to its last brace.
    pub(super) fn object(&mut self) -> Result<&'a str, Stop> {
        if !self.at("{")? {
            return Err(Stop::Broken);
        }
        let end = FirstObject::default().close_in(self.rest.as_bytes()).ok_or(Stop::Cut)?;
        let (object, rest) = self.rest.split_at(end);
        self.rest = rest;
        Ok(object)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_is_there_or_not_or_may_still_come() {
        for (rest, expected) in [
            (" \n<a>x", Ok(true)),
            ("<b>", Ok(false)),
            ("", Err(Stop::Cut)),
            (" <", Err(Stop::Cut)),
            ("<\u{FFFD}", Err(Stop::Cut)),
            ("<\u{FFFD}x", Ok(false)),
            ("\u{3000}<a>", Ok(true)),
        ] {
            assert_eq!(Cursor::new(rest).at("<a>"), expected, "{rest:?}");
        }
    }

    #[test]
    fn text_up_to_a_tag_ends_at_any_other_one() {
        for (rest, expected, left) in [
            ("k </a>x", Ok("k "), 1),
            ("k", Err(Stop::Cut), 1),
            ("k</", Err(Stop::Cut), 2),
            ("k<\u{FFFD}", Err(Stop::Cut), 4),
            ("k<b></a>", Err(Stop::Broken), 7),
        ] {
            let mut block = Cursor::new(rest);
            assert_eq!((block.until_tag("</a>"), block.left()), (expected, left), "{rest:?}");
        }
    }

    #[test]
    fn each_part_is_read_past_its_end() {
        let mut block = Cursor::new(" f \n{\"a\": \"}\"} <a>v</a>");
        assert_eq!(block.name(), Ok("f"));
        block.start_arguments();
        assert_eq!(block.object(), Ok("{\"a\": \"}\"}"));
        assert_eq!(block.object(), Err(Stop::Broken));
        assert_eq!((block.expect("<a>"), block.until("</a>"), block.left()), (Ok(()), Ok("v"), 0));
        assert_eq!((block.until("</a>"), block.name(), block.arguments_left()), (Err(Stop::Cut), Err(Stop::Cut), Some(20)));
    }
}
