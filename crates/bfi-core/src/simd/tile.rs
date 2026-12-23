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
