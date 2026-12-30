//! The memory every projection passes through on its way from the file, kept from one job to the
//! next so that a read asks the system for none. It belongs to no reader: one that has no job holds
//! none, and what lies here can go when the system has no memory for an expert.

use bfi_core::zeroed_vec;

use crate::moe::paged_sizes::ReaderBuffers;

/// What one job reads and converts into. Each buffer is empty, or as large as the budget counts it
/// from the start.
#[derive(Default)]
pub(super) struct Buffers {
    read: Vec<u8>,
    converted: Vec<u8>,
}

/// The memory of [`Buffers`], of no specified contents.
pub(super) struct Memory<'a> {
    /// What the file's bytes are read into.
    pub(super) read: &'a mut [u8],
    /// What a type that is held as another is converted into.
    pub(super) converted: &'a mut [u8],
}

impl Buffers {
    /// Their memory, of `sizes`: those that are empty ask the system for it.
    pub(super) fn memory(&mut self, sizes: ReaderBuffers) -> anyhow::Result<Memory<'_>> {
        for (buffer, size) in [(&mut self.read, sizes.read), (&mut self.converted, sizes.converted)] {
            if buffer.is_empty() {
                *buffer = zeroed_vec(usize::try_from(size)?)?;
            }
        }
        Ok(Memory { read: &mut self.read, converted: &mut self.converted })
    }

    fn is_empty(&self) -> bool {
        self.read.is_empty() && self.converted.is_empty()
    }
}

/// The buffers that no job has now. With those that jobs have there are never more than readers:
/// a job makes new ones only when there are none here, or in place of its own.
#[derive(Default)]
pub(super) struct IdleBuffers(Vec<Buffers>);

impl IdleBuffers {
    /// Buffers for a job: those used last, or empty ones.
    pub(super) fn take(&mut self) -> Buffers {
        self.0.pop().unwrap_or_default()
    }

    /// Take back what a job had.
    pub(super) fn put(&mut self, buffers: Buffers) {
        if !buffers.is_empty() {
            self.0.push(buffers);
        }
    }

    /// Give all of them back to the system. False when there were none.
    pub(super) fn free(&mut self) -> bool {
        let any = !self.0.is_empty();
        self.0.clear();
        any
    }
}
