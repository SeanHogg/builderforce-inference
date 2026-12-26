//! What a chat template may cost. It comes with the model file, and it renders while the
//! engine is held, so one that does not end would hold up every request.

use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use minijinja::{escape_formatter, AutoEscape, Environment, Error, ErrorKind, Output, Template, Value};

use crate::jinja_compat::Raised;
use crate::prompt_error::PromptError;

/// The template instructions a render may run, and the bytes it may write. As many bytes again
/// may come out of its `{{ }}` (before any escaping) and `replace`, all together, also where a
/// `{% set %}` block or a macro captures the text. A conversation that is refused and rendered
/// again, folded, has these once for both renders.
///
/// Not a full bound on what a template costs: minijinja 2.24 has no hook in its other
/// operators and filters.
#[derive(Debug, Clone, Copy)]
pub struct TemplateLimits {
    pub instructions: u64,
    pub bytes: usize,
}

/// Over ten times what a conversation of a million tokens takes.
pub(super) const LIMITS: TemplateLimits = TemplateLimits { instructions: 20_000_000, bytes: 32 << 20 };

/// The bytes a render's strings may still take. Its clones share them.
#[derive(Clone)]
pub(crate) struct Room(Arc<AtomicUsize>);

impl Room {
    pub(crate) fn new(bytes: usize) -> Self {
        Self(Arc::new(AtomicUsize::new(bytes)))
    }

    /// Takes `bytes`, or fails as the end of the fuel does.
    pub(crate) fn take(&self, bytes: usize) -> Result<(), Error> {
        let left = self.0.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(bytes));
        left.map(drop).map_err(|_| Error::new(ErrorKind::OutOfFuel, "the template's strings are too long"))
    }
}

/// Takes what is written out of `room`, and passes it on where there is an `out`.
struct Counted<'a, 'o> {
    out: Option<&'a mut Output<'o>>,
    room: &'a Room,
    refused: Option<Error>,
}

impl fmt::Write for Counted<'_, '_> {
    fn write_str(&mut self, more: &str) -> fmt::Result {
        if let Err(e) = self.room.take(more.len()) {
            self.refused = Some(e);
            return Err(fmt::Error);
        }
        self.out.as_mut().map_or(Ok(()), |out| out.write_str(more))
    }
}

/// Holds the templates of `env` to `limits`, except for the bytes written, which [`render`]
/// counts. The room is for the shims that build strings.
pub(super) fn bound(env: &mut Environment, limits: TemplateLimits) -> Room {
    env.set_fuel(Some(limits.instructions));
    let room = Room::new(limits.bytes);
    let made = room.clone();
    env.set_formatter(move |out, state, value| {
        // Unescaped, a value is written as it displays: counted on its way out. To escape one
        // is minijinja's work, so it is counted first.
        let plain = matches!(state.auto_escape(), AutoEscape::None);
        let mut counted = Counted { out: plain.then_some(&mut *out), room: &made, refused: None };
        let written = fmt::write(&mut counted, format_args!("{value}"));
        match counted.refused {
            Some(refused) => Err(refused),
            None if plain => Ok(written?),
            None => escape_formatter(out, state, value),
        }
    });
    room
}

/// Render `template`, whose environment [`bound`] holds to `limits`, with the instructions and
/// output bytes `left` of them. Past them, and where the template itself refuses the
/// conversation, the error is a [`PromptError`]. A refusal takes what it used out of `left`.
pub(super) fn render(template: &Template, context: Value, limits: TemplateLimits, left: &mut TemplateLimits) -> Result<String> {
    let mut out = Capped { bytes: Vec::new(), room: left.bytes, full: false };
    let rendered = template.render_captured_to(context, &mut out).map(drop);
    match rendered {
        Ok(()) => Ok(String::from_utf8(out.bytes)?),
        Err(e) if out.full || out_of_fuel(&e) => Err(PromptError::Template(limits).into()),
        Err(e) => {
            let refused = causes::<Raised>(&e).next().map(|raised| {
                *left = TemplateLimits { instructions: raised.fuel_left, bytes: out.room };
                PromptError::Refused(raised.why.clone())
            });
            Err(refused.map_or_else(|| e.into(), Into::into))
        }
    }
}

/// Every `T` among `e` and the errors under it: one of a macro or block is a cause of its own.
fn causes<T: std::error::Error + 'static>(e: &Error) -> impl Iterator<Item = &T> {
    let all = std::iter::successors(Some(e as &(dyn std::error::Error + 'static)), |e| e.source());
    all.filter_map(|e| e.downcast_ref())
}

/// Whether the end of the fuel is behind `e`.
fn out_of_fuel(e: &Error) -> bool {
    causes::<Error>(e).any(|e| e.kind() == ErrorKind::OutOfFuel)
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
