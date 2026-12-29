//! Which types this CPU stores as interleaved groups (`simd::layout`), by what CPUID says of
//! its vector units. Every AVX-512 VNNI CPU has the group kernels ([`super::layout512`]), and
//! every other AVX2 one those of the K-quants ([`super::layout_avx2`]); not every CPU decodes
//! faster with them.
//!
//! A group kernel does a third of a row kernel's work per byte, so it gains where one core's
//! row kernel is slower than the memory that feeds it. No bit says that directly. [`STORED`]
//! has what was measured for each kind of CPU (`docs/bench/weight-layout-2026-12-25.md`); a CPU
//! of no known kind keeps its GGUF rows: what an earlier release ran there. A hypervisor can
//! hide bits, and the CPU is then taken for the kind that is left: an AMD AVX-512 CPU without
//! its width keeps rows, an Intel one that shows AVX-512 VNNI and hides AMX stores `Q4_K` and
//! `Q6_K` in groups. A wrong choice costs speed, never output, and `BFI_WEIGHT_LAYOUT=gguf`
//! undoes it.

use core::arch::x86_64::{__cpuid, __cpuid_count};

use bfi_gguf::{TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

/// Kinds of CPU, as far as the reported bits tell them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Units {
    /// Data paths of 256 bits: a 512-bit instruction takes two passes.
    Half,
    /// Intel, no width, but `AMX-INT8`. A marker for the server Xeons that were measured, not
    /// the cause of their gain: no decode kernel uses AMX.
    Amx,
    /// Intel with neither: AVX-512 VNNI is all that is known of it.
    IntelVnni,
    /// AMD without AVX-512 (Zen to Zen 3): AVX2 kernels.
    AmdAvx2,
    /// Intel with AVX-VNNI and no AVX-512 (client CPUs since Alder Lake): AVX2 group kernels.
    IntelAvxVnni,
    /// None of these, or 512-bit paths.
    Other,
}

/// The types each kind stores in groups, and what that rests on. All speeds behind it, decode
/// included, are historical: measured before the attention changes (`0640727`, `2764907`).
///
/// - `Half`: whole models on the EPYC 9V74 (runs 51854093930 and 51873562723) and no other CPU.
///   Unmeasured: all others that report it, such as a Zen 5 part that has, or is set to, half
///   width.
/// - `Amx`: speeds measured on the Xeon 6975P-C (run 51854093930), its AMX bit inferred, and
///   6973P-C (run 51873562723), its bit logged. Run 51854093930 logged no CPUID and stored
///   groups on every AVX-512 VNNI CPU, so its groups are no evidence of the bit: its 8573C
///   machines, which gained too, may be of this kind or `IntelVnni`. Later runs that log CPUID
///   found 8573C machines that hide the bit.
/// - `IntelVnni`: whole models on one Xeon Platinum 8573C that hides AMX (run 51887485641,
///   bit logged). `Q8_0` gained nothing from groups on a Xeon Platinum 8370C, whose K-quants
///   did gain, and keeps its rows. The rule is on the bits and not on models (AVX-512 VNNI
///   visible, AMX not), so it takes in CPUs that were not measured, for example Cascade Lake,
///   Tiger Lake and Rocket Lake. Only their speed is at risk.
/// - `AmdAvx2`: whole models on the EPYC 7763 (run 51912023545;
///   `docs/bench/weight-layout-amd-avx2-2026-12-26.md`). There is no `Q8_0` kernel. Assumed, not measured: that every other AMD CPU without AVX-512 is like it.
/// - `IntelAvxVnni`: one Core Ultra 7 165H (`docs/bench/core-ultra-165h-windows-2026-12-29.md`).
///   Assumed, not measured: that every other such CPU is like it. An Intel CPU with neither
///   AVX-512 nor AVX-VNNI keeps its rows: none was measured.
/// - `Other`: nothing changed. One such CPU was measured: an EPYC 9V45, whose hypervisor
///   reports neither width, decoded Qwen3-4B Q4_K_M 15% slower from groups (run 51873562723).
///   No measured CPU reports 512-bit paths.
const STORED: [(Units, &[u32]); 6] = [
    (Units::Half, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::Amx, &[TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0]),
    (Units::IntelVnni, &[TYPE_Q4_K, TYPE_Q6_K]),
    (Units::AmdAvx2, &[TYPE_Q4_K, TYPE_Q6_K]),
    (Units::IntelAvxVnni, &[TYPE_Q4_K, TYPE_Q6_K]),
    (Units::Other, &[]),
];

/// Who made the CPU: a hypervisor can hide a width, and an AMD CPU must not then pass for a Xeon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Vendor {
    Intel,
    Amd,
    #[default]
    Other,
}

impl Vendor {
    /// Of CPUID 0's EBX, EDX, ECX.
    fn of(words: [u32; 3]) -> Self {
        match words.map(u32::to_le_bytes).as_flattened() {
            b"GenuineIntel" => Vendor::Intel,
            b"AuthenticAMD" => Vendor::Amd,
            _ => Vendor::Other,
        }
    }
}

/// The bits the choice rests on, and nothing else.
#[derive(Clone, Copy, Debug, Default)]
struct Reported {
    /// Every feature the group kernels enable.
    avx512_vnni: bool,
    /// Any AVX-512 at all.
    avx512: bool,
    /// The VEX-encoded VNNI of CPUs that may have no AVX-512.
    avx_vnni: bool,
    /// CPUID [`WIDTHS_LEAF`] EAX, `None` where the CPU has no such leaf.
    widths: Option<u32>,
    /// CPUID 7.0 EDX.
    leaf7_edx: u32,
    vendor: Vendor,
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
        _ if !cpu.avx512_vnni && !cpu.avx512 && cpu.vendor == Vendor::Amd => Units::AmdAvx2,
        _ if !cpu.avx512_vnni && !cpu.avx512 && cpu.avx_vnni && cpu.vendor == Vendor::Intel => Units::IntelAvxVnni,
        _ if !cpu.avx512_vnni => Units::Other,
        Some(w) if w & FP512 != 0 => Units::Other,
        Some(w) if w & FP256 != 0 => Units::Half,
        // Also a hypervisor that answers the leaf with zeros.
        _ if cpu.vendor == Vendor::Intel && cpu.leaf7_edx & AMX_INT8 != 0 => Units::Amx,
        _ if cpu.vendor == Vendor::Intel => Units::IntelVnni,
        _ => Units::Other,
    }
}

fn stored(cpu: Reported) -> &'static [u32] {
    crate::simd::layout::stored_for(&STORED, units(cpu))
}

/// The types this CPU stores in groups.
pub(crate) fn types() -> &'static [u32] {
    // SAFETY: every x86_64 CPU has CPUID; a leaf is read only where its range reaches it (a
    // leaf beyond it answers with another leaf's registers).
    #[allow(unused_unsafe)]
    let (widths, leaf7_edx, vendor) = unsafe {
        let last_extended = __cpuid(0x8000_0000).eax;
        let widths = (last_extended >= WIDTHS_LEAF).then(|| __cpuid(WIDTHS_LEAF).eax);
        let first = __cpuid(0);
        let leaf7_edx = if first.eax >= 7 { __cpuid_count(7, 0).edx } else { 0 };
        (widths, leaf7_edx, [first.ebx, first.edx, first.ecx])
    };
    let avx512 = std::arch::is_x86_feature_detected!("avx512f");
    stored(Reported {
        avx512_vnni: super::vnni::avx512_vnni(),
        avx512,
        avx_vnni: super::vnni::avx_vnni(),
        widths,
        leaf7_edx,
        vendor: Vendor::of(vendor),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [u32; 3] = [TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0];
    /// An AVX-512 VNNI CPU of another vendor than Intel that reports no width and no AMX.
    const PLAIN: Reported = Reported { avx512_vnni: true, avx512: true, avx_vnni: false, widths: None, leaf7_edx: 0, vendor: Vendor::Amd };

    #[test]
    fn half_width_units_store_groups() {
        let epyc_9v74 = Reported { widths: Some(0x6), ..PLAIN };
        assert_eq!((units(epyc_9v74), stored(epyc_9v74)), (Units::Half, &ALL[..]));
    }

    #[test]
    fn full_width_units_keep_their_gguf_rows() {
        for leaf7_edx in [0, AMX_INT8] {
            let full = Reported { widths: Some(FP256 | FP512), leaf7_edx, vendor: Vendor::Intel, ..PLAIN };
            assert_eq!((units(full), stored(full)), (Units::Other, &[][..]), "the width goes before AMX");
        }
    }

    #[test]
    fn a_server_xeon_is_known_by_amx_and_stores_groups() {
        // Both are possible "no width" answers: no such leaf (`None`), or a leaf of zeros (`Some(0)`).
        for widths in [None, Some(0)] {
            let xeon = Reported { widths, leaf7_edx: AMX_INT8, vendor: Vendor::Intel, ..PLAIN };
            assert_eq!((units(xeon), stored(xeon)), (Units::Amx, &ALL[..]), "{widths:?}");
        }
    }

    #[test]
    fn amx_without_a_width_is_no_xeon_from_another_vendor() {
        for widths in [None, Some(0)] {
            let cpu = Reported { widths, leaf7_edx: AMX_INT8, ..PLAIN };
            assert_eq!((units(cpu), stored(cpu)), (Units::Other, &[][..]), "{widths:?}");
        }
    }

    #[test]
    fn a_cpu_that_reports_no_width_and_no_amx_keeps_its_gguf_rows_unless_it_is_intels() {
        for widths in [None, Some(0), Some(0x2)] {
            let cpu = Reported { widths, ..PLAIN };
            assert_eq!((units(cpu), stored(cpu)), (Units::Other, &[][..]), "{widths:?}");
        }
    }

    #[test]
    fn regression_a_xeon_without_amx_stores_its_k_quants_in_groups() {
        // regression: a Xeon Platinum 8573C whose hypervisor hides AMX kept every weight in rows
        // and decoded Qwen3-4B Q4_K_M 23% slower than from groups. `None` and `Some(0)` are both
        // possible "no width" answers.
        for widths in [None, Some(0)] {
            let xeon = Reported { widths, vendor: Vendor::Intel, ..PLAIN };
            assert_eq!((units(xeon), stored(xeon)), (Units::IntelVnni, &[TYPE_Q4_K, TYPE_Q6_K][..]), "{widths:?}");
        }
    }

    #[test]
    fn regression_an_epyc_9v45_keeps_its_gguf_rows() {
        // regression: every AVX-512 CPU stored groups, and this one decoded Qwen3-4B Q4_K_M 15% slower.
        // It reports EAX 2: neither width bit.
        let epyc_9v45 = Reported { widths: Some(0x2), ..PLAIN };
        assert_eq!((units(epyc_9v45), stored(epyc_9v45)), (Units::Other, &[][..]));
    }

    #[test]
    fn the_vendor_words_of_an_intel_and_an_amd_cpu() {
        assert_eq!(Vendor::of([0x756e_6547, 0x4965_6e69, 0x6c65_746e]), Vendor::Intel);
        assert_eq!(Vendor::of([0x6874_7541, 0x6974_6e65, 0x444d_4163]), Vendor::Amd);
        assert_eq!(Vendor::of([0; 3]), Vendor::Other);
    }

    #[test]
    fn a_cpu_without_any_vnni_keeps_its_gguf_rows_whatever_else_it_reports_unless_it_is_amds() {
        for widths in [None, Some(FP256), Some(FP512)] {
            for leaf7_edx in [0, AMX_INT8] {
                for vendor in [Vendor::Intel, Vendor::Other] {
                    let cpu = Reported { avx512_vnni: false, avx512: false, avx_vnni: false, widths, leaf7_edx, vendor };
                    assert!(stored(cpu).is_empty(), "{cpu:?}");
                }
                // Some AVX-512, but not what the kernels need.
                assert!(stored(Reported { avx512_vnni: false, widths, leaf7_edx, ..PLAIN }).is_empty());
            }
        }
    }

    #[test]
    fn regression_an_epyc_7763_stores_its_k_quants_in_groups() {
        // regression: no AVX2 CPU had kernels for groups, and this one decoded Q4_K_M models
        // more slowly than llama.cpp. It has no AVX-512. Its EAX 2 here is inferred, not
        // logged: the rule for it does not read the widths.
        let epyc_7763 = Reported { avx512_vnni: false, avx512: false, widths: Some(0x2), ..PLAIN };
        assert_eq!((units(epyc_7763), stored(epyc_7763)), (Units::AmdAvx2, &[TYPE_Q4_K, TYPE_Q6_K][..]));
    }

    #[test]
    fn regression_a_core_ultra_165h_stores_its_k_quants_in_groups() {
        // regression: every Intel CPU without AVX-512 kept its rows. Measured on this
        // one: see the report named at `STORED`.
        let core_ultra = Reported { avx512_vnni: false, avx512: false, avx_vnni: true, vendor: Vendor::Intel, ..PLAIN };
        assert_eq!((units(core_ultra), stored(core_ultra)), (Units::IntelAvxVnni, &[TYPE_Q4_K, TYPE_Q6_K][..]));
        // Some AVX-512 without what its group kernels need, or another vendor, is not that kind.
        assert!(stored(Reported { avx512: true, ..core_ultra }).is_empty());
        assert!(stored(Reported { vendor: Vendor::Other, ..core_ultra }).is_empty());
        assert_eq!(units(Reported { vendor: Vendor::Amd, ..core_ultra }), Units::AmdAvx2, "the AMD rule goes first");
    }
}
