//! Buffers whose allocation can fail. `vec![0.0; n]` and `to_vec` end the process when the
//! allocator refuses; a size that comes from a model's file must end in an error.
//!
//! The pages of a zeroed buffer come from the system so. What an unwritten page costs is the
//! system's rule: a Linux that overcommits takes memory for it when it is written, and Windows
//! counts all of the buffer at once, against its RAM and page file together. So ask for what will
//! be used, and not for the most that could be.

use std::alloc::{alloc_zeroed, Layout};

use anyhow::anyhow;

/// The system had no memory for a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{bytes} bytes could not be allocated")]
pub struct NoMemory {
    pub bytes: usize,
}

impl NoMemory {
    /// Whether it is what `e` comes from.
    pub fn caused(e: &anyhow::Error) -> bool {
        e.chain().any(|cause| cause.is::<Self>())
    }
}

/// # Safety
/// All-zero bytes are a value of the type.
pub unsafe trait Zeroed {}
unsafe impl Zeroed for f32 {}
unsafe impl Zeroed for u8 {}

/// `n` zeros, or an error from [`NoMemory`] when their memory cannot be had.
pub fn zeroed_vec<T: Zeroed>(n: usize) -> anyhow::Result<Vec<T>> {
    let layout = Layout::array::<T>(n).map_err(|_| anyhow!("{n} values do not fit the address space"))?;
    if layout.size() == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: the size is not zero.
    let ptr = unsafe { alloc_zeroed(layout) }.cast::<T>();
    // Only a refused allocation is an error. A Linux that overcommits can grant one it has no
    // memory for, and end the process when the pages are written.
    if ptr.is_null() {
        return Err(NoMemory { bytes: layout.size() }.into());
    }
    // SAFETY: the global allocator gave `ptr` for `n` values of `T`, all zero bytes.
    Ok(unsafe { Vec::from_raw_parts(ptr, n, n) })
}

/// A copy of `values`, or an error from [`NoMemory`] when its memory cannot be had.
pub fn copied<T: Copy>(values: &[T]) -> anyhow::Result<Vec<T>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len()).map_err(|_| NoMemory { bytes: std::mem::size_of_val(values) })?;
    copy.extend_from_slice(values);
    Ok(copy)
}

/// `spare` if it is `len` bytes and its allocation no more; what it holds stays. Any other is
/// freed here, before its owner asks for a new one, so the two never take memory together.
pub(crate) fn fitting(spare: Vec<u8>, len: usize) -> Option<Vec<u8>> {
    (spare.len() == len && spare.capacity() == len).then_some(spare)
}

#[cfg(test)]
mod tests {
    use anyhow::Context;

    use super::*;
    use crate::{Backend, CpuBackend, DType};

    #[test]
    fn a_buffer_is_zeros_of_its_length() {
        let mut v = zeroed_vec::<f32>(1000).unwrap();
        assert!(v.len() == 1000 && v.iter().all(|x| x.to_bits() == 0));
        v.push(1.0); // it grows as any other
        assert_eq!(v.len(), 1001);
        assert!(zeroed_vec::<u8>(0).unwrap().is_empty());
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn regression_a_size_the_system_refuses_is_an_error() {
        // regression: `alloc` ended the process or panicked for these, or wrapped the size.
        for dtype in [DType::F32, DType::F16, DType::Q8_0] {
            for shape in [[1 << 50, 32], [1 << 57, 32], [usize::MAX, 32]] {
                assert!(CpuBackend.alloc(&shape, dtype).is_err(), "{dtype:?} {shape:?}");
            }
            assert_eq!(CpuBackend.alloc(&[0, 32], dtype).unwrap().shape, [0, 32]);
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn a_refusal_is_known_under_what_was_said_about_it() {
        let refused = zeroed_vec::<u8>(1 << 60).context("an expert").context("a layer").unwrap_err();
        assert!(NoMemory::caused(&refused));
        assert_eq!(format!("{refused:#}"), format!("a layer: an expert: {} bytes could not be allocated", 1u64 << 60));
        assert!(!NoMemory::caused(&anyhow!("8 bytes could not be allocated")), "by its kind, not its words");
    }
}
