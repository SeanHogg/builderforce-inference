//! Buffers whose allocation can fail. `vec![0.0; n]` and `to_vec` end the process when the
//! allocator refuses; a size that comes from a model's file must end in an error. The pages
//! of a zeroed one come from the system so: a large buffer costs nothing until it is written.

use std::alloc::{alloc_zeroed, Layout};

use anyhow::{anyhow, ensure, Context};

/// # Safety
/// All-zero bytes are a value of the type.
pub(crate) unsafe trait Zeroed {}
unsafe impl Zeroed for f32 {}
unsafe impl Zeroed for u8 {}

pub(crate) fn zeroed_vec<T: Zeroed>(n: usize) -> anyhow::Result<Vec<T>> {
    let layout = Layout::array::<T>(n).map_err(|_| anyhow!("{n} values do not fit the address space"))?;
    if layout.size() == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: the size is not zero.
    let ptr = unsafe { alloc_zeroed(layout) }.cast::<T>();
    // Only a refused allocation is an error. A Linux that overcommits can grant one it has no
    // memory for, and end the process when the pages are written.
    ensure!(!ptr.is_null(), "{} bytes could not be allocated", layout.size());
    // SAFETY: the global allocator gave `ptr` for `n` values of `T`, all zero bytes.
    Ok(unsafe { Vec::from_raw_parts(ptr, n, n) })
}

/// A copy of `values`, or an error when its memory cannot be had.
pub fn copied<T: Copy>(values: &[T]) -> anyhow::Result<Vec<T>> {
    let mut copy = Vec::new();
    let refused = || format!("{} bytes could not be allocated", std::mem::size_of_val(values));
    copy.try_reserve_exact(values.len()).with_context(refused)?;
    copy.extend_from_slice(values);
    Ok(copy)
}

#[cfg(test)]
mod tests {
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
}
