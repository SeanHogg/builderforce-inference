//! The shared shape of every integer tile kernel ([`super::TileFn`]): the const-generic
//! width dispatch ([`tile_dispatch!`]) and the bounds check ([`tile_blocks`]), written
//! once for every architecture.

/// Widest tile any kernel instantiates ([`tile_dispatch!`]).
pub(crate) const MAX_TILE_TOKENS: usize = 8;

/// The tile width a matmul uses for an entry whose kernel takes up to `max_tokens`:
/// that, capped by `BFI_TILE_TOKENS` (1..=8) when set — an A/B and tuning knob, read
/// once per process. Results do not depend on it (each token's bits are the same at
/// any width).
pub(crate) fn tile_width(max_tokens: usize) -> usize {
    use std::sync::OnceLock;
    static CAP: OnceLock<usize> = OnceLock::new();
    let cap = *CAP.get_or_init(|| parse_tile_cap(std::env::var("BFI_TILE_TOKENS").ok().as_deref()));
    max_tokens.min(cap)
}

/// `BFI_TILE_TOKENS` as a cap: an integer in 1..=[`MAX_TILE_TOKENS`], else no cap.
fn parse_tile_cap(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=MAX_TILE_TOKENS).contains(n))
        .unwrap_or(MAX_TILE_TOKENS)
}

/// `fn $name(row, xs, stride, out)`: a [`super::TileFn`] over the const-generic kernel
/// `$kernel::<[$g,] T>` for `T = out.len()` (1..=[`MAX_TILE_TOKENS`]). The kernels are
/// `#[target_feature]` / `unsafe`; the table holding the entry is only installed once
/// its features were detected, which is the SAFETY of the call.
#[allow(unused_macros)]
macro_rules! tile_dispatch {
    ($name:ident, $blk:ty, $kernel:ident $(, $g:ty)?) => {
        fn $name(row: &[u8], xs: &[$blk], stride: usize, out: &mut [f32]) {
            // SAFETY: see the macro doc — this entry's table runs only where its target
            // features are present; the kernel checks every slice bound itself.
            unsafe {
                match out.len() {
                    1 => $kernel::<$($g,)? 1>(row, xs, stride, out),
                    2 => $kernel::<$($g,)? 2>(row, xs, stride, out),
                    3 => $kernel::<$($g,)? 3>(row, xs, stride, out),
                    4 => $kernel::<$($g,)? 4>(row, xs, stride, out),
                    5 => $kernel::<$($g,)? 5>(row, xs, stride, out),
                    6 => $kernel::<$($g,)? 6>(row, xs, stride, out),
                    7 => $kernel::<$($g,)? 7>(row, xs, stride, out),
                    8 => $kernel::<$($g,)? 8>(row, xs, stride, out),
                    n => panic!("tile of {n} tokens (1..={})", $crate::simd::tile::MAX_TILE_TOKENS),
                }
            }
        }
    };
}

/// `fn $name(packed, xs, stride, out)`: a [`super::GroupFn`] over the const-generic
/// group kernel `$kernel::<[$g,]* T>` for `T = out.len()` (1..=[`MAX_TILE_TOKENS`]).
/// SAFETY as [`tile_dispatch!`].
#[allow(unused_macros)]
macro_rules! group_dispatch {
    ($name:ident, $blk:ty, $kernel:ident $(, $g:tt)*) => {
        fn $name(
            packed: &[u8],
            xs: &[$blk],
            stride: usize,
            out: &mut [[f32; $crate::simd::repack::GROUP_ROWS]],
        ) {
            // SAFETY: see `tile_dispatch!` — the table runs only where its target
            // features are present; the kernel checks every slice bound itself.
            unsafe {
                match out.len() {
                    1 => $kernel::<$($g,)* 1>(packed, xs, stride, out),
                    2 => $kernel::<$($g,)* 2>(packed, xs, stride, out),
                    3 => $kernel::<$($g,)* 3>(packed, xs, stride, out),
                    4 => $kernel::<$($g,)* 4>(packed, xs, stride, out),
                    5 => $kernel::<$($g,)* 5>(packed, xs, stride, out),
                    6 => $kernel::<$($g,)* 6>(packed, xs, stride, out),
                    7 => $kernel::<$($g,)* 7>(packed, xs, stride, out),
                    8 => $kernel::<$($g,)* 8>(packed, xs, stride, out),
                    n => panic!("group of {n} tokens (1..={})", $crate::simd::tile::MAX_TILE_TOKENS),
                }
            }
        }
    };
}

/// One [`super::QuantDot`] table entry: the type, its activation format (`Q8K` /
/// `Q8_0`), the tile and its widest width, then the group's repack, kernel, bytes per
/// activation block, fewest prefill tokens and widest width.
#[allow(unused_macros)]
macro_rules! quant_entry {
    ($id:expr, $fmt:ident, $tile:expr, $tile_max:expr, $repack:expr, $group:expr,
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

/// Check a group call's shape and return its activation-block count: `packed` is whole
/// `group_bytes` group blocks (one per activation block), token `t`'s blocks start at
/// `xs[t·stride]`, and `tokens` results are wanted.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline]
pub(crate) fn group_blocks<B>(
    packed: &[u8],
    group_bytes: usize,
    xs: &[B],
    stride: usize,
    tokens: usize,
) -> usize {
    let nb = packed.len() / group_bytes;
    assert!(
        packed.len() == nb * group_bytes
            && stride >= nb
            && (1..=MAX_TILE_TOKENS).contains(&tokens)
            && xs.len() >= (tokens - 1) * stride + nb,
        "group shape: {} B packed ({group_bytes} B blocks), {} act blocks, stride {stride}, {tokens} tokens",
        packed.len(),
        xs.len()
    );
    nb
}

/// Check a tile call's shape and return the weight row's block count: `row` is whole
/// `block_bytes` blocks, token `t`'s `blocks · per_block` activation blocks start at
/// `xs[t·stride]`, and `tokens` results are wanted.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
#[inline]
pub(crate) fn tile_blocks<B>(
    row: &[u8],
    block_bytes: usize,
    per_block: usize,
    xs: &[B],
    stride: usize,
    tokens: usize,
) -> usize {
    let nb = row.len() / block_bytes;
    assert!(
        row.len() == nb * block_bytes
            && stride >= nb * per_block
            && (1..=MAX_TILE_TOKENS).contains(&tokens)
            && xs.len() >= (tokens - 1) * stride + nb * per_block,
        "tile shape: row {} B ({block_bytes} B blocks), {} act blocks, stride {stride}, {tokens} tokens",
        row.len(),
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
        assert_eq!(parse_tile_cap(None), MAX_TILE_TOKENS);
        assert_eq!(parse_tile_cap(Some("1")), 1);
        assert_eq!(parse_tile_cap(Some(" 4 ")), 4);
        assert_eq!(parse_tile_cap(Some("8")), 8);
        assert_eq!(parse_tile_cap(Some("0")), MAX_TILE_TOKENS);
        assert_eq!(parse_tile_cap(Some("9")), MAX_TILE_TOKENS);
        assert_eq!(parse_tile_cap(Some("wide")), MAX_TILE_TOKENS);
        assert!(tile_width(4) <= 4 && tile_width(4) >= 1);
    }
}
