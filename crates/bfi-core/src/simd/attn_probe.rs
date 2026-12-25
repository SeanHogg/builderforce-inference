//! Throwaway: attention's two row kernels with one head's rows as the KV cache holds them
//! (every 8th row, 4096 bytes apart) and back to back.
use super::prefill;
use bfi_gguf::synthetic_floats;
use std::hint::black_box;
use std::time::Instant;

fn ns(pairs: usize, mut f: impl FnMut()) -> f64 {
    let mut v: Vec<f64> = (0..15).map(|_| { let t = Instant::now(); for _ in 0..20 { f(); } t.elapsed().as_nanos() as f64 / (20 * pairs) as f64 }).collect();
    v.sort_by(f64::total_cmp);
    v[7]
}

#[test]
#[ignore]
fn time_attention_rows_by_stride() {
    let Some(a) = prefill::active().attn else { return println!("RES no row kernels") };
    let (d, keys) = (128, 512);
    for rows in [8, 32, 64] {
        let queries = synthetic_floats(rows * d, 1);
        for (what, hkv) in [("as cached, 4096 bytes apart", 8), ("back to back", 1)] {
            let kv = synthetic_floats(keys * hkv * d, 2);
            let mut dots = vec![0.0f32; rows];
            let dot = ns(rows * keys, || for s in 0..keys { (a.dots)(&kv[s * hkv * d..][..d], black_box(&queries), &mut dots) });
            let w: Vec<f32> = synthetic_floats(rows * keys, 3).iter().map(|x| x.abs() + 1e-3).collect();
            let mut out = vec![0.0f32; rows * d];
            let add = ns(rows * keys, || {
                for s0 in (0..keys).step_by(128) {
                    for (r0, o) in out.chunks_mut(4 * d).enumerate() {
                        let mut o: Vec<&mut [f32]> = o.chunks_mut(d).collect();
                        let ws: Vec<&[f32]> = (0..o.len()).map(|r| &w[(4 * r0 + r) * keys + s0..][..128]).collect();
                        (a.add_rows)(&mut o, &ws, black_box(&kv[s0 * hkv * d..]), hkv * d);
                    }
                }
            });
            let mut copy = vec![0.0f32; keys * d];
            let pack = ns(keys, || for s in 0..keys { copy[s * d..][..d].copy_from_slice(black_box(&kv[s * hkv * d..][..d])) });
            println!("RES attention | {rows} rows, {keys} keys, {what} | dot {dot:.2} ns a pair | add {add:.2} ns a pair | copy {pack:.1} ns a key |");
        }
        let mut w = synthetic_floats(rows * keys, 4);
        if let Some(softmax) = prefill::active().softmax {
            println!("RES attention | {rows} rows, softmax | {:.2} ns a pair |", ns(rows * keys, || w.chunks_exact_mut(keys).for_each(softmax)));
        }
    }
}
