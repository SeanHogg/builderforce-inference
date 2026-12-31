//! Native attention over an f16 KV cache, eight values per load. The same sums as
//! [`super::ops::attn_scores`] and [`super::ops::attn_values`], for heads whose width is a
//! multiple of [`STEP`].

use cubecl::prelude::*;

/// Values per vector.
pub const WIDTH: usize = 4;
/// Values of a head that one workgroup of [`attn_values`] computes.
pub const STEP: usize = 32;

/// The IEEE binary16 in the low half of each lane → f32 (no inf/NaN: the cache holds none).
#[cube]
fn halves<N: Size>(h: Vector<u32, N>) -> Vector<f32, N> {
    let sign = (h & Vector::new(32768u32)) << Vector::new(16u32);
    // Rebias the exponent. A half with exponent 0 has no implied one: take 2^-14 off again.
    let bits = ((h & Vector::new(32767u32)) << Vector::new(13u32)) + Vector::new(939_524_096u32);
    let normal = Vector::<f32, N>::reinterpret(bits);
    let small = (h & Vector::new(31744u32)).equal(Vector::new(0u32));
    let fixed = Vector::<f32, N>::reinterpret(bits + Vector::new(8_388_608u32)) - Vector::new(0.000_061_035_156f32);
    let value = select_many(small, fixed, normal);
    Vector::<f32, N>::reinterpret(Vector::<u32, N>::reinterpret(value) | sign)
}

/// Causal scores: `sc[r, s] = scale · q[r] · k[s, kv(r)]` for `s ≤ n_past + t(r)`, `-3e38` after.
/// Rows `r = t · hq + h`; grid `(ceil(s_len/64), rows)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn attn_scores<N: Size>(
    q: &Array<Vector<f32, N>>,
    kc: &Array<Vector<u32, N>>,
    sc: &mut Array<f32>,
    hq: u32,
    hkv: u32,
    d: u32,
    s_len: u32,
    n_past: u32,
    scale: f32,
) {
    let s = CUBE_POS_X * 64u32 + UNIT_POS;
    let r = CUBE_POS_Y;
    if s < s_len {
        let t = r / hq;
        let kvh = (r % hq) / (hq / hkv);
        let mut v = f32::new(-3.0e38_f32);
        if s <= n_past + t {
            let qb = r * (d / 4u32);
            let steps = d / 8u32;
            let kb = (s * hkv + kvh) * steps;
            let mut dot = Vector::<f32, N>::new(0.0f32);
            for i in 0..steps {
                let words = kc[usize::cast_from(kb + i)];
                let at = usize::cast_from(qb + i * 2u32);
                let a = q[at];
                let b = q[at + 1];
                let mut even = Vector::<f32, N>::empty();
                let mut odd = Vector::<f32, N>::empty();
                #[unroll]
                for j in 0..2usize {
                    even[j] = a[j * 2];
                    odd[j] = a[j * 2 + 1];
                    even[j + 2] = b[j * 2];
                    odd[j + 2] = b[j * 2 + 1];
                }
                dot += even * halves::<N>(words & Vector::new(65535u32));
                dot += odd * halves::<N>(words >> Vector::new(16u32));
            }
            v = (dot[0] + dot[1] + dot[2] + dot[3]) * scale;
        }
        sc[usize::cast_from(r * s_len + s)] = v;
    }
}

/// `out[r, i] = Σ_{s ≤ n_past + t(r)} p[r, s] · v[s, kv(r), i]`. Never touches cache rows past
/// the causal limit. A workgroup computes 32 `i` of one row: lane `u` takes eight of them
/// (`u % 4`) over every 16th `s`, so that a long context is not one lane's chain of loads.
/// Grid `(d / 32, rows)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn attn_values<N: Size>(
    sc: &Array<f32>,
    vc: &Array<Vector<u32, N>>,
    out: &mut Array<f32>,
    hq: u32,
    hkv: u32,
    d: u32,
    s_len: u32,
    n_past: u32,
) {
    let mut smem = SharedMemory::<Vector<f32, N>>::new(128usize);
    let u = UNIT_POS;
    let part = u % 4u32;
    let steps = d / 8u32;
    let i = CUBE_POS_X * 4u32 + part;
    let r = CUBE_POS_Y;
    let t = r / hq;
    let kvh = (r % hq) / (hq / hkv);
    let n_valid = n_past + t + 1u32;
    let pb = r * s_len;
    let first = u / 4u32;
    let mut even = Vector::<f32, N>::new(0.0f32);
    let mut odd = Vector::<f32, N>::new(0.0f32);
    let iters = (n_valid + 15u32 - first) / 16u32;
    for k in 0..iters {
        let s = first + k * 16u32;
        let p = Vector::<f32, N>::new(sc[usize::cast_from(pb + s)]);
        let words = vc[usize::cast_from((s * hkv + kvh) * steps + i)];
        even += p * halves::<N>(words & Vector::new(65535u32));
        odd += p * halves::<N>(words >> Vector::new(16u32));
    }
    let slot = usize::cast_from(u);
    smem[slot] = even;
    smem[slot + 64] = odd;
    sync_cube();
    if u < 4u32 {
        let mut even = Vector::<f32, N>::new(0.0f32);
        let mut odd = Vector::<f32, N>::new(0.0f32);
        #[unroll]
        for l in 0..16usize {
            even += smem[slot + l * 4];
            odd += smem[slot + 64 + l * 4];
        }
        let at = usize::cast_from(r * d + i * 8u32);
        #[unroll]
        for j in 0..4usize {
            out[at + j * 2] = even[j];
            out[at + j * 2 + 1] = odd[j];
        }
    }
}
