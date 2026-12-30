//! A long input computed in several passes. A pass holds rows for each of its tokens, so its
//! length bounds that memory; the bits that come out are the same wherever the input is cut.

use anyhow::Result;

use crate::arch::Model;
use crate::session::prompt_groups;
use crate::state::SeqState;

/// Compute `tokens`, which follow what `state` holds, in passes of at most `most` (1 or more).
/// `last` computes the final pass and gives the result; of the passes before it nothing but the
/// state is kept. `before` is told of each pass: the tokens `state` holds after it, and its own.
pub fn in_passes<T>(
    model: &dyn Model,
    tokens: &[u32],
    state: &mut SeqState,
    most: usize,
    mut before: impl FnMut(usize, usize),
    last: impl FnOnce(&[u32], &[i32], &mut SeqState) -> Result<T>,
) -> Result<T> {
    let (lead, end) = prompt_groups(tokens, most);
    for pass in lead.chunks(most) {
        before(state.n + pass.len(), pass.len());
        advance(model, pass, &positions(state, pass), state)?;
    }
    before(state.n + end.len(), end.len());
    last(end, &positions(state, end), state)
}

/// Append `tokens` and discard the output. A decoder commits all sequence state in `hidden`,
/// before the output norm and the vocabulary projection, so those are not computed.
pub(crate) fn advance(model: &dyn Model, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<()> {
    match model.decoder() {
        Some(decoder) => decoder.hidden(tokens, pos, state).map(drop),
        None => model.forward(tokens, pos, state).map(drop),
    }
}

/// The positions `tokens` take after what `state` holds.
fn positions(state: &SeqState, tokens: &[u32]) -> Vec<i32> {
    (state.n..state.n + tokens.len()).map(|at| at as i32).collect()
}
