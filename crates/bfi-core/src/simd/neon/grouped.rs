//! Which types an arm64 CPU stores as interleaved groups (`simd::layout`): `x86::grouped`'s
//! counterpart. The features that run the group kernels ([`super::layout`]) are the only thing
//! this rests on; no other bit was needed to tell the measured CPUs apart.

use bfi_gguf::{TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

/// Whether the CPU reports both `dotprod` and `i8mm`, and the types it then stores:
///
/// - with both: whole models on three Neoverse-N2 machines
///   (`docs/bench/weight-layout-2026-12-25.md`, run 51873562723). Unmeasured there: every other
///   CPU that reports them, such as an Apple M2 or a Neoverse-V2.
/// - without: no group kernel to read them.
const STORED: [(bool, &[u32]); 2] = [(true, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]), (false, &[])];

/// The types this CPU stores in groups.
pub(crate) fn types() -> &'static [u32] {
    crate::simd::layout::stored_for(&STORED, super::has_i8mm())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_is_stored_where_its_kernel_runs() {
        let kernels: Vec<u32> = super::super::layouts().iter().map(|k| k.layout.type_id).collect();
        assert_eq!(types(), kernels, "i8mm {}", super::super::has_i8mm());
    }
}
