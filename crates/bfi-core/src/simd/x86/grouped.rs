//! Which types this CPU stores as interleaved groups (`simd::layout`), by what CPUID says of
//! its vector units. Every AVX-512 VNNI CPU has the group kernels ([`super::layout512`]); not
//! every one decodes faster with them.
//!
//! A group kernel does a third of a row kernel's work per byte, so it gains where one core's
//! row kernel is slower than the memory that feeds it. That is so where the units are half as
//! wide as the instructions. [`STORED`] says what was measured for each kind of CPU
//! (`docs/bench/weight-layout-2026-12-25.md`); a CPU that reports none of it keeps its GGUF
//! rows, which is what an earlier release ran there.

use core::arch::x86_64::{__cpuid, __cpuid_count};

use bfi_gguf::{TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

/// What a CPU reports of its vector units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Units {
    /// Data paths of 256 bits: a 512-bit instruction takes two passes.
    Half,
    /// Data paths of 512 bits.
    Full,
    /// No width, but `AMX-INT8`.
    Amx,
    Unreported,
}

/// The types each kind stores in groups.
const STORED: [(Units, &[u32]); 4] = [
    (Units::Half, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::Full, &[]),
    (Units::Amx, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::Unreported, &[]),
];

/// CPUID 8000_001A EAX, "Performance Optimization Identifiers": the width of the FP/SIMD
/// execution data path (AMD64 Architecture Programmer's Manual volume 3, 24594 rev. 3.39,
/// E.4.12). It is the width in use: a CPU set to run at half width reports that one.
const WIDTHS_LEAF: u32 = 0x8000_001A;
const FP256: u32 = 1 << 2;
const FP512: u32 = 1 << 3;
/// CPUID 7.0 EDX.
const AMX_INT8: u32 = 1 << 25;

fn units(widths: Option<u32>, leaf7_edx: u32) -> Units {
    match widths {
        Some(w) if w & FP512 != 0 => Units::Full,
        Some(w) if w & FP256 != 0 => Units::Half,
        // Also a hypervisor that answers the leaf with zeros.
        _ if leaf7_edx & AMX_INT8 != 0 => Units::Amx,
        _ => Units::Unreported,
    }
}

fn stored(units: Units) -> &'static [u32] {
    STORED.iter().find(|(u, _)| *u == units).map_or(&[], |&(_, types)| types)
}

/// The types this CPU stores in groups.
pub(crate) fn types() -> &'static [u32] {
    // SAFETY: every x86_64 CPU has CPUID; a leaf is read only where its range reaches it (a
    // leaf beyond it answers with another leaf's registers).
    #[allow(unused_unsafe)]
    let (widths, leaf7_edx) = unsafe {
        let last_extended = __cpuid(0x8000_0000).eax;
        let widths = (last_extended >= WIDTHS_LEAF).then(|| __cpuid(WIDTHS_LEAF).eax);
        let leaf7_edx = if __cpuid(0).eax >= 7 { __cpuid_count(7, 0).edx } else { 0 };
        (widths, leaf7_edx)
    };
    stored(units(widths, leaf7_edx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_is_known_by_what_it_reports() {
        // EAX as CI machines answered it (run 51866894198).
        assert_eq!(units(Some(0x6), 0), Units::Half, "EPYC 9V74");
        assert_eq!(units(Some(0), AMX_INT8), Units::Amx, "Xeon Platinum 8573C under Hyper-V");
        assert_eq!(units(None, AMX_INT8), Units::Amx, "Xeon 6975P-C: no such leaf");
        assert_eq!(units(Some(FP256 | FP512), AMX_INT8), Units::Full, "the width goes first");
        for unknown in [None, Some(0), Some(0x2)] {
            assert_eq!(units(unknown, 0), Units::Unreported);
        }
    }

    #[test]
    fn regression_a_cpu_with_full_width_units_or_an_unknown_one_keeps_its_gguf_rows() {
        // regression: every AVX-512 CPU stored groups; on an EPYC 9V45 Qwen3-4B Q4_K_M decoded 15% slower.
        assert!(stored(Units::Full).is_empty() && stored(Units::Unreported).is_empty());
        for u in [Units::Half, Units::Amx] {
            assert_eq!(stored(u), [TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0], "{u:?}");
        }
    }
}
