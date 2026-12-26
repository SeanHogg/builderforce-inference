//! AMX int8 tiles: detection, configuration and the few instructions the tile kernels
//! ([`super::amx_wide`]) use. The intrinsics are not stable Rust (rust-lang/rust#126622),
//! so each is inline asm; the compiler itself never touches a tile register.
//!
//! `tdpbssd C, A, B` is `C[m][n] += Σ_k A[m][k] · B[k][n]` over i32 cells `C`, with `A[m][k]`
//! and `B[k][n]` four signed bytes each: up to 16 tokens × 16 weight rows × 64 weights.

use core::arch::asm;
use std::cell::Cell;
use std::sync::OnceLock;

use crate::simd::wide::TaskState;

/// Rows of a tile, and bytes of a row.
pub(super) const TILE_ROWS: usize = 16;
pub(super) const TILE_ROW_BYTES: usize = 64;

/// A tile's i32 cells: 16 rows (tokens) of 16 lanes (weight rows).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct Cells(pub [[i32; 16]; TILE_ROWS]);

/// Whether this process may run AMX int8 tiles: the CPU has them, the OS saves them, and
/// (Linux) granted their state to the process. `BFI_AMX=0` declines them, so one build can
/// be timed with and without.
pub(super) fn amx_int8() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BFI_AMX").is_none_or(|v| v != "0") && super::vnni::avx512_vnni() && cpu_and_os() && permitted())
}

/// CPUID's AMX-TILE and AMX-INT8, and XCR0's tile configuration and data state bits.
fn cpu_and_os() -> bool {
    const OSXSAVE: u32 = 1 << 27;
    const TILE_AND_INT8: u32 = 1 << 24 | 1 << 25;
    const TILE_STATE: u32 = 1 << 17 | 1 << 18;
    let leaf = |n: u32| core::arch::x86_64::__cpuid_count(n, 0);
    if leaf(0).eax < 7 || leaf(1).ecx & OSXSAVE == 0 || leaf(7).edx & TILE_AND_INT8 != TILE_AND_INT8 {
        return false;
    }
    let xcr0: u32;
    // SAFETY: `xgetbv` of register 0 exists where OSXSAVE is set; it only writes eax / edx.
    unsafe { asm!("xgetbv", in("ecx") 0, out("eax") xcr0, out("edx") _, options(nomem, nostack, preserves_flags)) };
    xcr0 & TILE_STATE == TILE_STATE
}

/// Ask Linux for the 8 KB tile data state, which it grants a process on request
/// (`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`), for all its threads.
#[cfg(target_os = "linux")]
fn permitted() -> bool {
    const SYS_ARCH_PRCTL: i64 = 158;
    const ARCH_REQ_XCOMP_PERM: i64 = 0x1023;
    const XFEATURE_XTILEDATA: i64 = 18;
    let got: i64;
    // SAFETY: this system call reads its two integer arguments and no memory; `syscall`
    // overwrites rcx and r11.
    unsafe {
        asm!("syscall", inlateout("rax") SYS_ARCH_PRCTL => got, in("rdi") ARCH_REQ_XCOMP_PERM, in("rsi") XFEATURE_XTILEDATA,
            lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    got == 0
}

/// No other system's rule for the tile state is known to this code, so none is used.
#[cfg(not(target_os = "linux"))]
fn permitted() -> bool {
    false
}

/// The palette-1 configuration of the kernels' tiles.
#[repr(C, align(64))]
struct Config {
    palette: u8,
    start_row: u8,
    reserved: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

thread_local! {
    /// How many [`TaskState`]s hold this thread's tiles, and the shape last loaded, if any.
    static TILES: Cell<(u32, Option<(usize, usize)>)> = const { Cell::new((0, None)) };
}

/// Keep the tile configuration between this thread's kernel calls. The last holder to go
/// releases the tiles: a thread that keeps them makes the OS save 8 KB at every switch, and
/// keeps the core from its deepest idle states (Intel 64 and IA-32 Architectures
/// Optimization Reference Manual, 248966-050, chapter 20).
pub(super) fn hold() -> TaskState {
    let (holders, loaded) = TILES.get();
    TILES.set((holders + 1, loaded));
    TaskState::until_dropped(|| {
        let (holders, loaded) = TILES.get();
        if holders > 1 {
            return TILES.set((holders - 1, loaded));
        }
        TILES.set((0, None));
        if loaded.is_some() {
            // SAFETY: something was loaded, so this CPU has tiles.
            unsafe { asm!("tilerelease", out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _, options(nomem, nostack, preserves_flags)) };
        }
    })
}

/// Load, unless this thread has it already: tmm0 and tmm1 `tokens` × 16 cells, tmm2 `tokens`
/// rows of `steps` dwords of activations, tmm3 `steps` rows of 16 dwords of weights. It
/// stays loaded while the result, or an outer [`hold`], lives.
/// SAFETY (caller): [`amx_int8`] held; `tokens` and `steps` are in 1..=16.
pub(super) unsafe fn configure(tokens: usize, steps: usize) -> TaskState {
    let held = hold();
    let (holders, loaded) = TILES.get();
    if loaded != Some((tokens, steps)) {
        let mut c = Config { palette: 1, start_row: 0, reserved: [0; 14], colsb: [0; 16], rows: [0; 16] };
        let full = TILE_ROW_BYTES as u16;
        for (i, (rows, colsb)) in [(tokens, full), (tokens, full), (tokens, 4 * steps as u16), (steps, full)].into_iter().enumerate() {
            (c.rows[i], c.colsb[i]) = (rows as u8, colsb);
        }
        // SAFETY: a valid 64-byte palette-1 configuration (the caller's bounds). It may
        // replace a loaded one.
        unsafe { asm!("ldtilecfg [{}]", in(reg) &c, options(readonly, nostack, preserves_flags)) };
        TILES.set((holders, Some((tokens, steps))));
    }
    held
}

/// `out = acts · weights`: one product under a [`configure`]d `tokens`, `steps`.
/// SAFETY (caller): that configuration is loaded; `acts + t · stride` has `4 · steps`
/// readable bytes per token, `weights` 64 per step.
#[inline(always)]
pub(super) unsafe fn product(acts: *const u8, stride: usize, weights: *const u8, out: &mut Cells) {
    // SAFETY: the caller's; `out` holds 16 rows of 64 bytes.
    unsafe {
        asm!(
            "tilezero tmm0",
            "tileloadd tmm2, [{a} + {s}*1]",
            "tileloadd tmm3, [{w} + {row}*1]",
            "tdpbssd tmm0, tmm2, tmm3",
            "tilestored [{o} + {row}*1], tmm0",
            a = in(reg) acts, s = in(reg) stride, w = in(reg) weights, o = in(reg) out.0.as_mut_ptr(), row = in(reg) TILE_ROW_BYTES,
            out("tmm0") _, out("tmm2") _, out("tmm3") _,
            options(nostack, preserves_flags),
        )
    };
}

/// `out[p] = Σ_q acts_q · weights[p][q]` for two weight planes over four consecutive
/// 64-weight products, under a configuration of `tokens` and 16 steps. The two sums take
/// turns, so one product's latency is spent on the other's.
/// SAFETY (caller): that configuration is loaded; `acts` is four activation tiles of
/// `tokens` rows of 64 bytes, one after the other, and each plane 4 KB.
#[inline(always)]
pub(super) unsafe fn plane_products(acts: *const u8, tokens: usize, planes: [*const u8; 2], out: &mut [Cells; 2]) {
    macro_rules! step {
        ($at_w:literal) => {
            concat!(
                "tileloadd tmm2, [{a} + {row}*1]\n",
                "add {a}, {tile}\n",
                "tileloadd tmm3, [{w0} + {row}*1 + ", $at_w, "]\n",
                "tdpbssd tmm0, tmm2, tmm3\n",
                "tileloadd tmm3, [{w1} + {row}*1 + ", $at_w, "]\n",
                "tdpbssd tmm1, tmm2, tmm3\n",
            )
        };
    }
    let [o0, o1] = out;
    // SAFETY: the caller's; each output holds 16 rows of 64 bytes.
    unsafe {
        asm!(
            "tilezero tmm0",
            "tilezero tmm1",
            step!("0"),
            step!("1024"),
            step!("2048"),
            step!("3072"),
            "tilestored [{o0} + {row}*1], tmm0",
            "tilestored [{o1} + {row}*1], tmm1",
            a = inout(reg) acts => _, tile = in(reg) tokens * TILE_ROW_BYTES, w0 = in(reg) planes[0], w1 = in(reg) planes[1], row = in(reg) TILE_ROW_BYTES,
            o0 = in(reg) o0.0.as_mut_ptr(), o1 = in(reg) o1.0.as_mut_ptr(),
            out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
            options(nostack),
        )
    };
}

#[cfg(test)]
#[path = "amx_tests.rs"]
mod tests;
