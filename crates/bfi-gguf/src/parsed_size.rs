//! What a parsed header takes in memory, counted as its parse counts it against a limit
//! ([`crate::header_cursor`]): for a limit over the headers of several files.

use crate::header::{MetaValue, ModelHeader, TensorInfo};

impl ModelHeader {
    /// The least limit [`Self::from_bytes_within`] parses this header under.
    pub(crate) fn parsed_bytes(&self) -> usize {
        let pair = |(key, value): (&String, &MetaValue)| size_of::<(String, MetaValue)>() + key.len() + behind(value);
        self.metadata.iter().map(pair).sum::<usize>() + tensors_bytes(&self.tensors)
    }
}

/// What `tensors` take of a header's [`ModelHeader::parsed_bytes`].
pub(crate) fn tensors_bytes(tensors: &[TensorInfo]) -> usize {
    tensors.iter().map(|t| size_of::<TensorInfo>() + t.name.len() + size_of_val(t.dims.as_slice())).sum()
}

/// What `value` holds besides itself.
fn behind(value: &MetaValue) -> usize {
    match value {
        MetaValue::String(text) => text.len(),
        MetaValue::Array(items) => size_of_val(items.as_slice()) + items.iter().map(behind).sum::<usize>(),
        _ => 0,
    }
}
