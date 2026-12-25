//! Byte scans of JSON text that arrives a piece at a time: which bytes are inside a
//! string, and where the first `{…}` closes. Each byte is read once.

/// Whether the bytes read so far end inside a JSON string.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Quotes {
    in_string: bool,
    escape: bool,
}

impl Quotes {
    /// Just after an opening quote.
    pub(crate) fn opened() -> Self {
        Self { in_string: true, escape: false }
    }

    pub(crate) fn in_string(self) -> bool {
        self.in_string
    }

    /// Read `c`: true when it is structure, false when it is a quote or string content.
    pub(crate) fn outside(&mut self, c: u8) -> bool {
        if !self.in_string {
            self.in_string = c == b'"';
            return !self.in_string;
        }
        if self.escape {
            self.escape = false;
        } else if c == b'\\' {
            self.escape = true;
        } else if c == b'"' {
            self.in_string = false;
        }
        false
    }
}

/// Finds the end of the first `{…}` whose braces balance (brackets are not counted).
#[derive(Debug, Default)]
pub(crate) struct FirstObject {
    depth: usize,
    quotes: Quotes,
    closed: bool,
}

impl FirstObject {
    /// Read on. The index just past the closing brace, when it is in `bytes`; the object
    /// closes once, so every later call returns `None`.
    pub(crate) fn close_in(&mut self, bytes: &[u8]) -> Option<usize> {
        if self.closed {
            return None;
        }
        #[cfg(test)]
        crate::test_work::add(crate::test_work::Work::Scanned, bytes.len());
        for (i, &c) in bytes.iter().enumerate() {
            if self.depth == 0 {
                // Quotes before the first `{` are not JSON's.
                self.depth = usize::from(c == b'{');
            } else if self.quotes.outside(c) {
                match c {
                    b'{' => self.depth += 1,
                    b'}' => self.depth -= 1,
                    _ => {}
                }
                if self.depth == 0 {
                    self.closed = true;
                    return Some(i + 1);
                }
            }
        }
        None
    }
}
