//! Which types this CPU stores as interleaved groups (`simd::layout`), by what CPUID says of
//! its vector units. Every AVX-512 VNNI CPU has the group kernels ([`super::layout512`]); not
//! every one decodes faster with them.
//!
//! A group kernel does a third of a row kernel's work per byte, so it gains where one core's
//! row kernel is slower than the memory that feeds it. No bit says that directly. [`STORED`]
//! has what was measured for each kind of CPU (`docs/bench/weight-layout-2026-12-25.md`); a CPU
//! of no known kind, or behind a hypervisor that hides the bits, keeps its GGUF rows: what an
//! earlier release ran there.

use core::arch::x86_64::{__cpuid, __cpuid_count};

use bfi_gguf::{TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

/// Kinds of CPU, as far as the reported bits tell them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Units {
    /// Data paths of 256 bits: a 512-bit instruction takes two passes.
    Half,
    /// Data paths of 512 bits.
    Full,
    /// No width, but `AMX-INT8`. A marker for the server Xeons that were measured, not the
    /// cause of their gain: no kernel here uses AMX.
    Amx,
    /// None of these, or no AVX-512 VNNI.
    Other,
}

/// The types each kind stores in groups, and what that rests on:
///
/// - `Half`: whole models on an EPYC 9V74 (run 51854093930). Unmeasured: every other CPU that
///   reports it, such as a Zen 5 part that has, or is set to, half width.
/// - `Full`: whole models on an EPYC 9V45, where groups were slower (run 51836324118).
/// - `Amx`: whole models on two Xeon 6975P-C and two Xeon Platinum 8573C (run 51854093930).
///   The Xeon 6973P-C has kernel timings only (run 51866894198).
/// - `Other`: nothing changed. One such CPU was measured, a Xeon Platinum 8370C (same run),
///   and gained; which bits would tell its like from the unmeasured rest is open.
const STORED: [(Units, &[u32]); 4] = [
    (Units::Half, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::Full, &[]),
    (Units::Amx, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::Other, &[]),
];

/// The bits the choice rests on, and nothing else.
#[derive(Clone, Copy, Debug, Default)]
struct Reported {
    /// Every feature the group kernels enable.
    avx512_vnni: bool,
    /// CPUID [`WIDTHS_LEAF`] EAX, `None` where the CPU has no such leaf.
    widths: Option<u32>,
    /// CPUID 7.0 EDX.
    leaf7_edx: u32,
}

/// CPUID 8000_001A EAX, "Performance Optimization Identifiers": the width of the FP/SIMD
/// execution data path (AMD64 Architecture Programmer's Manual volume 3, 24594 rev. 3.39,
/// E.4.12). It is the width in use: a CPU set to run at half width reports that one.
const WIDTHS_LEAF: u32 = 0x8000_001A;
const FP256: u32 = 1 << 2;
const FP512: u32 = 1 << 3;
/// In CPUID 7.0 EDX.
const AMX_INT8: u32 = 1 << 25;

fn units(cpu: Reported) -> Units {
    match cpu.widths {
        _ if !cpu.avx512_vnni => Units::Other,
        Some(w) if w & FP512 != 0 => Units::Full,
        Some(w) if w & FP256 != 0 => Units::Half,
        // Also a hypervisor that answers the leaf with zeros.
        _ if cpu.leaf7_edx & AMX_INT8 != 0 => Units::Amx,
        _ => Units::Other,
    }
}

fn stored(cpu: Reported) -> &'static [u32] {
    let units = units(cpu);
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
    stored(Reported { avx512_vnni: super::vnni::avx512_vnni(), widths, leaf7_edx })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [u32; 3] = [TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0];
    /// An AVX-512 VNNI CPU that reports no width and no AMX.
    const PLAIN: Reported = Reported { avx512_vnni: true, widths: None, leaf7_edx: 0 };

    #[test]
    fn half_width_units_store_groups() {
        let epyc_9v74 = Reported { widths: Some(0x6), ..PLAIN };
        assert_eq!((units(epyc_9v74), stored(epyc_9v74)), (Units::Half, &ALL[..]));
    }

    #[test]
    fn regression_full_width_units_keep_their_gguf_rows() {
        // regression: every AVX-512 CPU stored groups, and an EPYC 9V45 decoded Qwen3-4B Q4_K_M 15% slower.
        for leaf7_edx in [0, AMX_INT8] {
            let full = Reported { widths: Some(FP256 | FP512), leaf7_edx, ..PLAIN };
            assert_eq!((units(full), stored(full)), (Units::Full, &[][..]), "the width goes before AMX");
        }
    }

    #[test]
    fn a_server_xeon_is_known_by_amx_and_stores_groups() {
        // The Xeon 6975P-C has no such leaf; the hypervisor of an 8573C answers it with zeros.
        for widths in [None, Some(0)] {
            let xeon = Reported { widths, leaf7_edx: AMX_INT8, ..PLAIN };
            assert_eq!((units(xeon), stored(xeon)), (Units::Amx, &ALL[..]), "{widths:?}");
        }
    }

    #[test]
    fn a_cpu_that_reports_no_width_and_no_amx_keeps_its_gguf_rows() {
        for widths in [None, Some(0), Some(0x2)] {
            let cpu = Reported { widths, ..PLAIN };
            assert_eq!((units(cpu), stored(cpu)), (Units::Other, &[][..]), "{widths:?}");
        }
    }

    #[test]
    fn a_cpu_without_avx512_vnni_keeps_its_gguf_rows_whatever_else_it_reports() {
        for widths in [None, Some(FP256), Some(FP512)] {
            for leaf7_edx in [0, AMX_INT8] {
                assert!(stored(Reported { avx512_vnni: false, widths, leaf7_edx }).is_empty());
            }
        }
    }
}
