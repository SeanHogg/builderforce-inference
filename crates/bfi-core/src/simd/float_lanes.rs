//! A prefill's softmax and SwiGLU, written once over a level's float vector
//! ([`FloatLanes`]): the scalar loops of `cpu::elementwise`, `N` elements at a time, the
//! same float operations per element in the same order (the softmax's sum stays one running
//! sum in key order), `exp` as `simd::expf` describes it. So the bits are the scalar loops'.
//!
//! Everything here is `inline(always)`: a level calls it from a function that enables the
//! level's features.

/// `N` f32 in a register. SAFETY (every function, caller): the level's features are enabled
/// in the calling body.
pub(super) trait FloatLanes<const N: usize> {
    type V: Copy;
    unsafe fn splat(x: f32) -> Self::V;
    unsafe fn load(x: &[f32; N]) -> Self::V;
    unsafe fn store(v: Self::V, out: &mut [f32; N]);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// The larger of `v` and `m`; `m` where `v` is a NaN.
    unsafe fn max(v: Self::V, m: Self::V) -> Self::V;
    /// `e` where `v` is finite, else 0.
    unsafe fn where_finite(v: Self::V, e: Self::V) -> Self::V;
    /// `a` where `x ≥ 0`, else (and for a NaN) `b`.
    unsafe fn where_nonnegative(x: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// `exp(x)` for `x ≤ 0` (`-inf` gives 0, a NaN stays NaN).
    unsafe fn exp_nonpositive(x: Self::V) -> Self::V;
    /// `−|x|`.
    unsafe fn neg_abs(x: Self::V) -> Self::V;
}

/// `f(at, lanes)` over `xs`, `N` at a time from `at`; a last short chunk goes through a
/// zero-padded copy.
#[inline(always)]
fn by_lanes<const N: usize>(xs: &mut [f32], mut f: impl FnMut(usize, &mut [f32; N])) {
    let (whole, rest) = xs.as_chunks_mut::<N>();
    let n = whole.len();
    whole.iter_mut().enumerate().for_each(|(i, c)| f(N * i, c));
    if !rest.is_empty() {
        let mut c = [0.0; N];
        c[..rest.len()].copy_from_slice(rest);
        f(N * n, &mut c);
        rest.copy_from_slice(&c[..rest.len()]);
    }
}

/// `cpu::elementwise::softmax_row_scalar`. SAFETY (caller): `L`'s.
#[inline(always)]
pub(super) unsafe fn softmax<L: FloatLanes<N>, const N: usize>(row: &mut [f32]) {
    // SAFETY (whole body): the caller's.
    unsafe {
        let mut max = L::splat(f32::NEG_INFINITY);
        let (whole, rest) = row.as_chunks::<N>();
        for c in whole {
            max = L::max(L::load(c), max);
        }
        let mut lanes = [0.0; N];
        L::store(max, &mut lanes);
        let max = L::splat(lanes.iter().chain(rest).fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m }));
        by_lanes::<N>(row, |_, c| {
            let v = L::load(c);
            // Non-finite scores weigh 0; adding that 0 leaves the running sum's bits.
            L::store(L::where_finite(v, L::exp_nonpositive(L::sub(v, max))), c);
        });
    }
    let mut sum = 0.0f32;
    for &e in row.iter() {
        sum += e;
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// `gate[i] = silu_f(gate[i]) · up[i]`: `exp(−|x|)` serves both branches of `sigmoid_f`.
/// SAFETY (caller): `L`'s.
#[inline(always)]
pub(super) unsafe fn swiglu<L: FloatLanes<N>, const N: usize>(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: gate vs up");
    by_lanes::<N>(gate, |i, g| {
        let mut last = [0.0f32; N];
        let u = up[i..].first_chunk::<N>().unwrap_or_else(|| {
            last[..up.len() - i].copy_from_slice(&up[i..]);
            &last
        });
        // SAFETY: the caller's.
        unsafe {
            let (x, one) = (L::load(g), L::splat(1.0));
            let z = L::exp_nonpositive(L::neg_abs(x));
            // `1 / (1 + z)` for x ≥ 0, else `z / (1 + z)`.
            let sig = L::div(L::where_nonnegative(x, one, z), L::add(one, z));
            L::store(L::mul(L::mul(x, sig), L::load(u)), g);
        }
    });
}
