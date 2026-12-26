//! What a chat template may cost. It comes with the model file, and it renders while the
//! engine is held, so one that does not end would hold up every request.

use std::io::{self, Write};

use anyhow::Result;
use minijinja::{Error, ErrorKind, Template, Value};

use crate::prompt_error::PromptError;

/// The template instructions a render may run, and the bytes it may write.
///
/// Neither bounds a string the template builds without writing it. `~`, `+`, a `{% set %}`
/// block and the like make a whole string in one instruction, and minijinja calls nothing of
/// ours there, so a template that doubles one some 40 times asks for terabytes, which ends the
/// process. Only a hostile model file does that.
#[derive(Debug, Clone, Copy)]
pub struct TemplateLimits {
    pub instructions: u64,
    pub bytes: usize,
}

/// Over ten times what a conversation of a million tokens takes.
pub(super) const LIMITS: TemplateLimits = TemplateLimits { instructions: 20_000_000, bytes: 32 << 20 };

/// Render `template`, whose environment has the fuel of `limits`.
pub(super) fn render(template: &Template, context: Value, limits: TemplateLimits) -> Result<String> {
    let mut out = Capped { bytes: Vec::new(), room: limits.bytes, full: false };
    let rendered = template.render_captured_to(context, &mut out).map(drop);
    match rendered {
        Ok(()) => Ok(String::from_utf8(out.bytes)?),
        Err(e) if out.full || out_of_fuel(&e) => Err(PromptError::Template(limits).into()),
        Err(e) => Err(e.into()),
    }
}

/// Whether `e`, or an error of a macro or block under it, is the end of the fuel.
fn out_of_fuel(e: &Error) -> bool {
    let causes = std::iter::successors(Some(e as &dyn std::error::Error), |e| e.source());
    causes.filter_map(|e| e.downcast_ref::<Error>()).any(|e| e.kind() == ErrorKind::OutOfFuel)
}

/// Keeps what is written while there is room for it.
struct Capped {
    bytes: Vec<u8>,
    room: usize,
    full: bool,
}

impl Write for Capped {
    fn write(&mut self, more: &[u8]) -> io::Result<usize> {
        if more.len() > self.room {
            self.full = true;
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        self.room -= more.len();
        self.bytes.extend_from_slice(more);
        Ok(more.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
