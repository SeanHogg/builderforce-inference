//! The x86 tables of `simd::prefill`.

use super::vnni::{avx512_vnni, avx_vnni};
use super::{attn256, attn512, available, exp256, exp512, vnni_wide, wide256};
use crate::simd::act::quantize_by;
use crate::simd::prefill::{AttnRows, Detected, Prefill};
use crate::simd::{attn_rows, float_lanes};

/// The multi-token tables (`simd::prefill`), in the order `super::best` picks.
pub(in crate::simd) static PREFILL: [Detected; 3] = [(avx512_vnni, &PREFILL_AVX512), (avx_vnni, &PREFILL_AVX_VNNI), (available, &PREFILL_AVX2)];

/// `fn $softmax(row)`, `fn $swiglu(gate, up)` and `fn $quantize(x, qs)`: the shared loops over
/// lanes `$lanes`.
macro_rules! float_loops {
    ($softmax:ident, $swiglu:ident, $quantize:ident, $lanes:ty, $n:literal, $features:literal) => {
        #[target_feature(enable = $features)]
        fn $softmax(row: &mut [f32]) {
            // SAFETY: the lanes' features are this function's.
            unsafe { float_lanes::softmax::<$lanes, $n>(row) }
        }
        #[target_feature(enable = $features)]
        fn $swiglu(gate: &mut [f32], up: &[f32]) {
            // SAFETY: as above.
            unsafe { float_lanes::swiglu::<$lanes, $n>(gate, up) }
        }
        #[target_feature(enable = $features)]
        fn $quantize(x: &[f32], qs: &mut [i8]) -> f32 {
            // SAFETY: as above.
            unsafe { quantize_by::<$lanes>(x, qs) }
        }
    };
}
float_loops!(softmax_avx2, swiglu_avx2, quantize_avx2, exp256::Ymm, 8, "avx2,fma,f16c");
float_loops!(softmax_avx512, swiglu_avx512, quantize_avx512, exp512::Zmm, 16, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");

// SAFETY (every closure of the three tables): `simd::prefill` uses a table only after the
// check beside it in [`PREFILL`] held.
static PREFILL_AVX512: Prefill = Prefill {
    attn: Some(AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn512::Avx512Rows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn512::Avx512Rows, 4>(outs, w, v, stride) },
    }),
    softmax: Some(|row| unsafe { softmax_avx512(row) }),
    swiglu: Some(|gate, up| unsafe { swiglu_avx512(gate, up) }),
    quantize: Some(|x, qs| unsafe { quantize_avx512(x, qs) }),
    wide: &vnni_wide::WIDE,
};
static PREFILL_AVX2: Prefill = Prefill {
    attn: Some(AttnRows {
        dots: |k, q, out| unsafe { attn_rows::dots::<attn256::Avx2Rows>(k, q, out) },
        add_rows: |outs, w, v, stride| unsafe { attn_rows::add_rows::<attn256::Avx2Rows, { attn256::WIDE }>(outs, w, v, stride) },
    }),
    softmax: Some(|row| unsafe { softmax_avx2(row) }),
    swiglu: Some(|gate, up| unsafe { swiglu_avx2(gate, up) }),
    quantize: Some(|x, qs| unsafe { quantize_avx2(x, qs) }),
    wide: &wide256::AVX2,
};
static PREFILL_AVX_VNNI: Prefill = Prefill { wide: &wide256::AVX_VNNI, ..PREFILL_AVX2 };
