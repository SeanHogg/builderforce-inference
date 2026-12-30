//! The memory every projection passes through on its way from the file, kept from one job to the
//! next so that a read asks the system for none. It belongs to no reader: one that has no job holds
//! none, and what lies here can go when the system has no memory for an expert.

use bfi_core::zeroed_vec;

/// What one job reads the file's bytes into: empty, or as large as the budget counts it from the
/// start.
#[derive(Default)]
pub(super) struct Buffer(Vec<u8>);

impl Buffer {
    /// Its memory, of `size` bytes and no specified contents: an empty one asks the system for it.
    pub(super) fn memory(&mut self, size: u64) -> anyhow::Result<&mut [u8]> {
        if self.0.is_empty() {
            self.0 = zeroed_vec(usize::try_from(size)?)?;
        }
        Ok(&mut self.0)
    }
}

/// The buffers that no job has now. With those that jobs have there are never more than readers:
/// a job makes a new one only when there is none here, or in place of its own.
#[derive(Default)]
pub(super) struct IdleBuffers(Vec<Buffer>);

impl IdleBuffers {
    /// A buffer for a job: the one used last, or an empty one.
    pub(super) fn take(&mut self) -> Buffer {
        self.0.pop().unwrap_or_default()
    }

    /// Take back what a job had.
    pub(super) fn put(&mut self, buffer: Buffer) {
        if !buffer.0.is_empty() {
            self.0.push(buffer);
        }
    }

    /// Give all of them back to the system. False when there were none.
    pub(super) fn free(&mut self) -> bool {
        let any = !self.0.is_empty();
        self.0.clear();
        any
    }
}
