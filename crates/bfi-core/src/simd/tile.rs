//! The shared shape of every integer kernel, written once for every architecture:
//! - the tile and group table ([`quant_table!`]), which owns the type mapping;
//! - the const-generic width dispatch ([`width_dispatch!`]);
//! - the bounds check ([`kernel_blocks`]);
//! - the K-quant epilogue ([`k_fold`]);
//! - the two tuning knobs (`BFI_TILE_TOKENS`, `BFI_GROUP_MIN_TOKENS`).

use std::ops::RangeInclusive;

/// Widest tile any kernel instantiates ([`width_dispatch!`]).
pub(crate) const MAX_TILE_TOKENS: usize = 8;

/// The tile width a matmul uses for an entry whose kernel takes up to `max_tokens`:
/// that, capped by `BFI_TILE_TOKENS` (1..=8) when set — an A/B and tuning knob, read
/// once per process. Results do not depend on it (each token's bits are the same at
/// any width). It does not reach the 16-row groups, whose tokens come in panels of
/// `simd::wide::WIDE_TOKENS`.
pub(crate) fn tile_width(max_tokens: usize) -> usize {
    use std::sync::OnceLock;
    static CAP: OnceLock<usize> = OnceLock::new();
    let cap = *CAP.get_or_init(|| env_usize("BFI_TILE_TOKENS", 1..=MAX_TILE_TOKENS).unwrap_or(MAX_TILE_TOKENS));
    max_tokens.min(cap)
}

/// Fewest tokens for which a matmul repacks into groups: the entry's measured
/// `min_tokens`, unless `BFI_GROUP_MIN_TOKENS` (an integer ≥ 1, read once per process)
/// overrides it for every type. This is an A/B and tuning knob: a huge value forces the
/// 1-row tiles only, and 1 forces groups. Results do not depend on it (the group and
/// the tile give the same bits).
pub(crate) fn group_min_tokens(min_tokens: usize) -> usize {
    use std::sync::OnceLock;
    static FORCED: OnceLock<Option<usize>> = OnceLock::new();
    FORCED.get_or_init(|| env_usize("BFI_GROUP_MIN_TOKENS", 1..=usize::MAX)).unwrap_or(min_tokens)
}

/// A tuning knob from the environment: `None` when unset; when set but not an integer
/// in `range`, one line on stderr (each knob is read once per process) and `None`.
fn env_usize(name: &str, range: RangeInclusive<usize>) -> Option<usize> {
    let value = std::env::var(name).ok();
    parse_env_usize(value.as_deref(), &range).unwrap_or_else(|bad| {
        eprintln!("bfi: {name}={bad:?} is not an integer in {}..={}; ignored", range.start(), range.end());
        None
    })
}

/// `value` as an integer in `range`: `Ok(None)` when unset, `Err(value)` when set but
/// unparseable or out of range.
fn parse_env_usize(value: Option<&str>, range: &RangeInclusive<usize>) -> Result<Option<usize>, String> {
    match value {
        None => Ok(None),
        Some(v) => v.trim().parse::<usize>().ok().filter(|n| range.contains(n)).map(Some).ok_or_else(|| v.to_string()),
    }
}

/// `fn $name(…, out)` over the const-generic kernel `$kernel::<[$g,]* T>` for
/// `T = out.len()` (1..=[`MAX_TILE_TOKENS`]):
/// - `tile`: a [`super::TileFn`] `(row, xs, stride, out: &mut [f32])`;
/// - `group`: a [`super::GroupFn`] `(packed, xs, stride, out: &mut [[f32; 8]])`.
///
/// The kernels are `#[target_feature]` / `unsafe`. The table holding the entry is only
/// installed once its features were detected, which is the SAFETY of the call.
#[allow(unused_macros)]
macro_rules! width_dispatch {
    (tile $name:ident, $blk:ty, $kernel:ident $(, $g:tt)*) => {
        width_dispatch!(@fn $name, $kernel, [$($g),*], "tile", [u8], $blk, f32);
    };
    (group $name:ident, $blk:ty, $kernel:ident $(, $g:tt)*) => {
        width_dispatch!(@fn $name, $kernel, [$($g),*], "group", [u8], $blk,
            [f32; $crate::simd::repack::GROUP_ROWS]);
    };
    (@fn $name:ident, $kernel:ident, [$($g:tt),*], $what:literal, $w:ty, $blk:ty, $out:ty) => {
        fn $name(w: &$w, xs: &[$blk], stride: usize, out: &mut [$out]) {
            // SAFETY: see the macro doc — this entry's table runs only where its target
            // features are present; the kernel checks every slice bound itself.
            unsafe {
                match out.len() {
                    1 => $kernel::<$($g,)* 1>(w, xs, stride, out),
                    2 => $kernel::<$($g,)* 2>(w, xs, stride, out),
                    3 => $kernel::<$($g,)* 3>(w, xs, stride, out),
                    4 => $kernel::<$($g,)* 4>(w, xs, stride, out),
                    5 => $kernel::<$($g,)* 5>(w, xs, stride, out),
                    6 => $kernel::<$($g,)* 6>(w, xs, stride, out),
                    7 => $kernel::<$($g,)* 7>(w, xs, stride, out),
                    8 => $kernel::<$($g,)* 8>(w, xs, stride, out),
                    n => panic!(
                        concat!($what, " of {} tokens (1..={})"),
                        n,
                        $crate::simd::tile::MAX_TILE_TOKENS
                    ),
                }
            }
        }
    };
}

/// The [`super::QuantDot`] table of the seven tiled types. Each architecture passes
/// only its kernels, in the order `Q8_0, Q1_0, PQ2_0, PTQ1_0, Q4_K, Q5_K, Q6_K`:
/// - `tiles`: the 1-row tiles;
/// - `groups`: the group kernels;
/// - `widths`: `(1-row tile width, K-quant tile width, group width)`;
/// - `min_tokens`: a `[usize; 7]` of each type's group threshold, measured on that
///   architecture.
///
/// This macro owns the rest of each type's mapping, written once: its activation format,
/// repack and group block bytes.
///
/// `q8_repacks: [..4]` (optional, after `min_tokens`) replaces the four q8-layout
/// repacks: a table whose q8 group kernels read the `smmla` mm layout (i8mm,
/// `repack::repack_*_mm`) passes those. Without it the 4-byte step layout is used.
#[allow(unused_macros)]
macro_rules! quant_table {
    (tiles: [$q8:expr, $q1:expr, $pq2:expr, $ptq1:expr, $q4k:expr, $q5k:expr, $q6k:expr $(,)?],
     groups: [$gq8:expr, $gq1:expr, $gpq2:expr, $gptq1:expr, $gq4k:expr, $gq5k:expr, $gq6k:expr $(,)?],
     widths: ($tile:expr, $k_tile:expr, $group:expr),
     min_tokens: $m:expr) => {
        quant_table!(
            tiles: [$q8, $q1, $pq2, $ptq1, $q4k, $q5k, $q6k],
            groups: [$gq8, $gq1, $gpq2, $gptq1, $gq4k, $gq5k, $gq6k],
            widths: ($tile, $k_tile, $group),
            min_tokens: $m,
            q8_repacks: [
                $crate::simd::repack::repack_q8_0,
                $crate::simd::repack::repack_q1_0,
                $crate::simd::repack::repack_pq2_0,
                $crate::simd::repack::repack_ptq1_0
            ]
        )
    };
    (tiles: [$q8:expr, $q1:expr, $pq2:expr, $ptq1:expr, $q4k:expr, $q5k:expr, $q6k:expr $(,)?],
     groups: [$gq8:expr, $gq1:expr, $gpq2:expr, $gptq1:expr, $gq4k:expr, $gq5k:expr, $gq6k:expr $(,)?],
     widths: ($tile:expr, $k_tile:expr, $group:expr),
     min_tokens: $m:expr,
     q8_repacks: [$r8:expr, $r1:expr, $rpq2:expr, $rptq1:expr $(,)?]) => {{
        use $crate::simd::repack as r;
        &[
            quant_table!(@e bfi_gguf::TYPE_Q8_0, Q8_0, $q8, $tile, $r8, $gq8, r::GROUP_BLOCK_BYTES, $m[0], $group),
            quant_table!(@e bfi_gguf::TYPE_Q1_0, Q8_0, $q1, $tile, $r1, $gq1, r::GROUP_BLOCK_BYTES, $m[1], $group),
            quant_table!(@e bfi_gguf::TYPE_PQ2_0, Q8_0, $pq2, $tile, $rpq2, $gpq2, r::GROUP_BLOCK_BYTES, $m[2], $group),
            quant_table!(@e bfi_gguf::TYPE_PTQ1_0, Q8_0, $ptq1, $tile, $rptq1, $gptq1, r::GROUP_BLOCK_BYTES, $m[3], $group),
            quant_table!(@e bfi_gguf::TYPE_Q4_K, Q8K, $q4k, $k_tile, r::repack_q4_k, $gq4k, r::K_GROUP_BYTES, $m[4], $group),
            quant_table!(@e bfi_gguf::TYPE_Q5_K, Q8K, $q5k, $k_tile, r::repack_q5_k, $gq5k, r::K_GROUP_BYTES, $m[5], $group),
            quant_table!(@e bfi_gguf::TYPE_Q6_K, Q8K, $q6k, $k_tile, r::repack_q6_k, $gq6k, r::K_GROUP_BYTES, $m[6], $group),
        ]
    }};
    (@e $id:expr, $fmt:ident, $tile:expr, $tile_max:expr, $repack:expr, $group:expr,
     $group_bytes:expr, $min_tokens:expr, $group_max:expr) => {
        $crate::simd::QuantDot {
            type_id: $id,
            tile: $crate::simd::QuantTile::$fmt(
                $tile,
                $crate::simd::GroupDot {
                    repack: $repack,
                    dot: $group,
                    group_bytes: $group_bytes,
                    min_tokens: $min_tokens,
                    max_tokens: $group_max,
                },
            ),
            max_tokens: $tile_max,
        }
    };
}

/// Check a kernel call's shape and return its weight block count. `what` (`"tile"` /
/// `"group"`) names the kernel in the panic. `w` is whole `block_bytes` blocks; token
/// `t`'s `blocks · per_block` activation blocks start at `xs[t·stride]`; `tokens`
/// results are wanted. A group block covers one activation block (`per_block = 1`).
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline]
pub(crate) fn kernel_blocks<B>(
    what: &str,
    w: &[u8],
    block_bytes: usize,
    per_block: usize,
    xs: &[B],
    stride: usize,
    tokens: usize,
) -> usize {
    let nb = w.len() / block_bytes;
    assert!(
        w.len() == nb * block_bytes
            && stride >= nb * per_block
            && (1..=MAX_TILE_TOKENS).contains(&tokens)
            && xs.len() >= (tokens - 1) * stride + nb * per_block,
        "{what} shape: {} B of weights ({block_bytes} B blocks), {} act blocks, stride {stride}, {tokens} tokens",
        w.len(),
        xs.len()
    );
    nb
}

/// The K-quant epilogue every tile and group kernel shares: fold one block's exact
/// integers `S` and `M` into a (row, token) accumulator, `acc + d·d_y·S + m·d_y·M`, in
/// f64. `d·d_y` is exact in f64, and `d·d_y·S` and `m·d_y·M` (large, nearly cancelling
/// for the mins) lose nothing to f32. The vector group kernels perform the same IEEE
/// operations per lane, so both paths give the same bits.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) fn k_fold(acc: f64, d: f32, m: f32, dy: f32, s: i32, mm: i32) -> f64 {
    let acc = (f64::from(d) * f64::from(dy)).mul_add(f64::from(s), acc);
    (f64::from(m) * f64::from(dy)).mul_add(f64::from(mm), acc)
}

/// [`k_fold`] for a format whose offset shares `d` (`Q6_K`): `S + M` as one integer.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) fn k_fold_merged(acc: f64, d: f32, dy: f32, s: i32) -> f64 {
    (f64::from(d) * f64::from(dy)).mul_add(f64::from(s), acc)
}

/// A K-quant tile's f64 accumulators, rounded once to the f32 results.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) fn k_round(acc: &[f64], out: &mut [f32]) {
    for (o, &a) in out.iter_mut().zip(acc) {
        *o = a as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_cap_accepts_only_widths_the_kernels_instantiate() {
        let cap = |v| parse_env_usize(v, &(1..=MAX_TILE_TOKENS)).ok().flatten().unwrap_or(MAX_TILE_TOKENS);
        assert_eq!(cap(None), MAX_TILE_TOKENS);
        assert_eq!(cap(Some("1")), 1);
        assert_eq!(cap(Some(" 4 ")), 4);
        assert_eq!(cap(Some("8")), 8);
        assert_eq!(cap(Some("0")), MAX_TILE_TOKENS);
        assert_eq!(cap(Some("9")), MAX_TILE_TOKENS);
        assert_eq!(cap(Some("wide")), MAX_TILE_TOKENS);
        assert!(tile_width(4) <= 4 && tile_width(4) >= 1);
    }

    #[test]
    fn the_group_threshold_override_takes_only_a_positive_integer() {
        let min = |v| parse_env_usize(v, &(1..=usize::MAX)).ok().flatten();
        assert_eq!(min(None), None);
        assert_eq!(min(Some("1")), Some(1));
        assert_eq!(min(Some(" 9999 ")), Some(9999));
        assert_eq!(min(Some("0")), None);
        assert_eq!(min(Some("-3")), None);
        assert_eq!(min(Some("many")), None);
    }

    #[test]
    fn regression_a_set_but_invalid_knob_is_reported_not_silently_ignored() {
        // regression: an unparseable BFI_TILE_TOKENS / BFI_GROUP_MIN_TOKENS fell back
        // without a word; it is now an Err (printed once by `env_usize`).
        assert_eq!(parse_env_usize(Some("wide"), &(1..=8)), Err("wide".to_string()));
        assert_eq!(parse_env_usize(Some("9"), &(1..=8)), Err("9".to_string()));
        assert_eq!(parse_env_usize(Some("0"), &(1..=usize::MAX)), Err("0".to_string()));
        assert_eq!(parse_env_usize(None, &(1..=8)), Ok(None));
    }
}
