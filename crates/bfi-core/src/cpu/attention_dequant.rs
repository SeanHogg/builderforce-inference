//! A prefill's packed K/V rows dequantized ONCE per attention call.
//!
//! [`super::attention::attend`] cuts a prefill into units of at most
//! `MAX_UNIT_TOKENS` query tokens per K/V head, and every unit dequantizes each key and
//! value row it sees (F16 keys, any packed values): a 512-token prefill converted each
//! row about 32 times. When a call has more query tokens than one unit holds, the
//! visible rows are dequantized once into F32 here (in parallel, whole rows) and the call
//! runs the in-place F32 path. A key's score is `dot_f32(dequantized row, q) · scale` and
//! a value's contribution `axpy` of the dequantized row on both paths, so every output
//! keeps its bits; a decode (one token) never comes here.

use bfi_gguf::dequant_tensor;

use super::attention::Values;
use super::gemv::Kernel;
use super::ggml_ty;
use super::matmul::RowKernel;
use crate::{par, DType};

/// Most F32 bytes one dequantized K or V copy may take; a longer context keeps the
/// per-unit dequantize instead of allocating more.
const MAX_COPY_BYTES: usize = 64 << 20;
/// Fewest values one dequantize task converts.
const MIN_TASK_ELEMS: usize = 1 << 14;

/// The F32 copies of the K and V rows a call dequantizes once (`None`: read as they are).
pub(super) struct Unpacked {
    pub k: Option<Vec<f32>>,
    pub v: Option<Vec<f32>>,
    /// The V rows are the K rows (one cache given as both), so `k` is the copy of both.
    pub v_is_k: bool,
}

impl Unpacked {
    /// What the call reads its V rows from, `values` being what it was given.
    pub(super) fn values<'a>(&'a self, values: Values<'a>) -> Values<'a> {
        let copy = if self.v_is_k { &self.k } else { &self.v };
        copy.as_deref().map_or(values, Values::F32)
    }
}

/// The most bytes the copies of one call take over a cache in `dtype` whose K and V rows have
/// `values` values each; `one_cache` when the V rows are the K rows.
pub fn unpacked_kv_bytes(dtype: DType, values: usize, one_cache: bool) -> u64 {
    let Ok(ty) = ggml_ty(dtype.ggml_id()) else { return 0 };
    if dtype == DType::F32 {
        return 0;
    }
    // V rows are always copied, K rows only for a kernel that dequantizes them.
    let keys = RowKernel::new(ty).whole_row_dequant().is_some();
    let copies = if keys && !one_cache { 2 } else { 1 };
    copies * (values as u64).saturating_mul(4).min(MAX_COPY_BYTES as u64)
}

/// The copies for `tq` queries over `rows` K/V rows of `d` values, or `None` when the
/// call keeps its rows as they are: one unit's tokens or fewer (`unit_tokens`), nothing
/// packed, or a copy larger than [`MAX_COPY_BYTES`].
pub(super) fn once(keys: Kernel<'_>, values: Values<'_>, (tq, rows, d): (usize, usize, usize), unit_tokens: usize) -> Option<Unpacked> {
    if d == 0 || tq <= unit_tokens || rows * d * std::mem::size_of::<f32>() > MAX_COPY_BYTES {
        return None;
    }
    let keys = keys.whole_row_dequant();
    let v_is_k = match (keys, values) {
        (Some((kt, w, _)), Values::Packed { ty, bytes, .. }) => kt.id == ty.id && std::ptr::eq(w.as_ptr(), bytes.as_ptr()),
        _ => false,
    };
    let k = keys.map(|(ty, w, rb)| unpack(tq, ty, w, rb, rows, d));
    let v = match values {
        Values::Packed { ty, bytes, row_bytes } if !v_is_k => Some(unpack(tq, ty, bytes, row_bytes, rows, d)),
        _ => None,
    };
    (k.is_some() || v.is_some()).then_some(Unpacked { k, v, v_is_k })
}

/// Rows `0..rows` of `bytes` (`row_bytes` each, whole blocks of `ty`) as F32, whole rows
/// per task: each row is dequantized exactly as alone, on the pool of the call's `tq`
/// query tokens.
fn unpack(tq: usize, ty: &'static bfi_gguf::GgmlType, bytes: &[u8], row_bytes: usize, rows: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d];
    let per_task = (MIN_TASK_ELEMS / d.max(1)).max(1);
    par::for_each_chunk_indexed(par::Pool::for_tokens(tq), &mut out, per_task * d, |c, part| {
        let r0 = c * per_task;
        let n = part.len() / d;
        dequant_tensor(ty, &bytes[r0 * row_bytes..(r0 + n) * row_bytes], part).expect("whole blocks, checked by the caller");
    });
    out
}

#[cfg(test)]
mod tests {
    use bfi_gguf::{f32_to_f16, lookup_type, synthetic_floats, TYPE_F16};

    use super::super::attention::{attend, MAX_UNIT_TOKENS};
    use super::*;

    #[test]
    fn regression_a_prefill_dequantizes_f16_kv_once_and_keeps_the_bits() {
        // regression: every unit of a prefill dequantized each F16 K/V row it saw; the
        // rows are now dequantized once per call and attended as F32. The outputs must
        // equal the per-unit path bit for bit (the per-unit path is what a call of one
        // unit's tokens or fewer still runs, and what `attend` ran before).
        let (hkv, reps, d) = (2, 2, 64);
        let hq = hkv * reps;
        for tq in [MAX_UNIT_TOKENS + 1, 3 * MAX_UNIT_TOKENS + 5] {
            let tk = tq;
            let q = synthetic_floats(tq * hq * d, 31);
            let kf = synthetic_floats(tk * hkv * d, 32);
            let vf = synthetic_floats(tk * hkv * d, 33);
            let f16 = |xs: &[f32]| xs.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect::<Vec<u8>>();
            let (kb, vb) = (f16(&kf), f16(&vf));
            let ty = lookup_type(TYPE_F16).unwrap();
            let keys = Kernel::packed(TYPE_F16, &kb, d).unwrap().unwrap();
            let values = Values::Packed { ty, bytes: &vb, row_bytes: 2 * d };
            assert!(keys.whole_row_dequant().is_some(), "F16 keys are dequantized whole rows");
            let un = once(keys, values, (tq, tk * hkv, d), MAX_UNIT_TOKENS).expect("a prefill unpacks once");
            let (k32, v32) = (un.k.unwrap(), un.v.unwrap());
            let got = attend(&q, keys, values, (tq, hq, d), (tk, hkv), true);
            // The per-unit path, one query token at a time (never more than one unit).
            let mut want = Vec::with_capacity(got.len());
            for t in 0..tq {
                let qt = &q[t * hq * d..(t + 1) * hq * d];
                let seen = t + 1;
                want.extend(attend(qt, keys, values, (1, hq, d), (seen, hkv), true));
            }
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tq={tq}");
            // The copies are the rows' own dequantized values.
            let mut row = vec![0.0f32; d];
            for r in [0, tk * hkv - 1] {
                dequant_tensor(ty, &kb[r * 2 * d..(r + 1) * 2 * d], &mut row).unwrap();
                assert_eq!(&k32[r * d..(r + 1) * d], &row[..]);
                dequant_tensor(ty, &vb[r * 2 * d..(r + 1) * 2 * d], &mut row).unwrap();
                assert_eq!(&v32[r * d..(r + 1) * d], &row[..]);
            }
        }
    }

    #[test]
    fn one_cache_given_as_both_is_copied_once_and_attends_as_two_equal_ones() {
        let (hq, d, tq) = (4, 64, MAX_UNIT_TOKENS + 3);
        let q = synthetic_floats(tq * hq * d, 41);
        let rows: Vec<u8> = synthetic_floats(tq * d, 42).iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect();
        let again = rows.clone();
        let ty = lookup_type(TYPE_F16).unwrap();
        let keys = Kernel::packed(TYPE_F16, &rows, d).unwrap().unwrap();
        let [one, two] = [&rows, &again].map(|bytes| Values::Packed { ty, bytes, row_bytes: 2 * d });
        let copies = |values| {
            let un = once(keys, values, (tq, tq, d), MAX_UNIT_TOKENS).unwrap();
            (un.k.is_some(), un.v.is_some(), un.values(values).is_packed())
        };
        assert_eq!(copies(one), (true, false, false));
        assert_eq!(copies(two), (true, true, false));
        let bits = |values| -> Vec<u32> {
            attend(&q, keys, values, (tq, hq, d), (tq, 1), true).iter().map(|x| x.to_bits()).collect()
        };
        assert_eq!(bits(one), bits(two));
    }

    #[test]
    fn the_planned_bytes_are_those_of_the_copies_a_call_makes() {
        let (d, tq) = (64, MAX_UNIT_TOKENS + 1);
        for dtype in [DType::F16, DType::Q8_0] {
            let ty = lookup_type(dtype.ggml_id()).unwrap();
            let row_bytes = d / ty.block_elems * ty.block_bytes;
            let (k, v) = (vec![0u8; tq * row_bytes], vec![0u8; tq * row_bytes]);
            let keys = Kernel::packed(ty.id, &k, d).unwrap().unwrap();
            for (bytes, one_cache) in [(&k, true), (&v, false)] {
                let un = once(keys, Values::Packed { ty, bytes, row_bytes }, (tq, tq, d), MAX_UNIT_TOKENS).unwrap();
                let copied: usize = [&un.k, &un.v].into_iter().flatten().map(|copy| copy.len() * 4).sum();
                assert_eq!(unpacked_kv_bytes(dtype, tq * d, one_cache), copied as u64, "{dtype:?}, one cache: {one_cache}");
            }
        }
        assert_eq!(unpacked_kv_bytes(DType::F32, 1 << 20, false), 0, "read in place");
        assert_eq!(unpacked_kv_bytes(DType::Q8_0, usize::MAX, false), MAX_COPY_BYTES as u64, "a longer cache is not copied");
    }

    #[test]
    fn a_decode_or_short_verify_keeps_its_rows_as_they_are() {
        let d = 64;
        let kf = vec![0.5f32; 4 * d];
        assert!(once(Kernel::F32(&kf, d), Values::F32(&kf), (100, 4, d), MAX_UNIT_TOKENS).is_none(), "F32 K/V: nothing to unpack");
        let vb = vec![0u8; 4 * 2 * d];
        let ty = lookup_type(TYPE_F16).unwrap();
        let packed = Values::Packed { ty, bytes: &vb, row_bytes: 2 * d };
        assert!(once(Kernel::F32(&kf, d), packed, (1, 4, d), MAX_UNIT_TOKENS).is_none(), "a decode");
        assert!(once(Kernel::F32(&kf, d), packed, (MAX_UNIT_TOKENS, 4, d), MAX_UNIT_TOKENS).is_none(), "one unit");
        assert!(once(Kernel::F32(&kf, d), packed, (MAX_UNIT_TOKENS + 1, 4, d), MAX_UNIT_TOKENS).is_some_and(|u| u.k.is_none() && u.v.is_some()));
    }
}
