//! Every reader of a weight the CPU may store interleaved gives what the GGUF rows give, at
//! row counts that leave the last group padded. On a CPU without layouts the backend tests
//! run the GGUF rows themselves.

use super::*;
use crate::cpu::CpuBackend;
use crate::simd::layout::{LayoutDot, Q4_K, Q6_K, Q8_0};
use crate::{Backend, DType, Storage, Tensor};
use bfi_gguf::{dequant_tensor, lookup_type, synthetic_blocks, synthetic_floats};

const N_IN: usize = 512;
const TYPES: [DType; 3] = [DType::Q4_K, DType::Q6_K, DType::Q8_0];

fn gguf(dtype: DType, n_out: usize, seed: u32) -> Vec<u8> {
    let ty = lookup_type(dtype.ggml_id()).unwrap();
    synthetic_blocks(ty.id, n_out * N_IN / ty.block_elems, seed).unwrap()
}

fn upload(dtype: DType, n_out: usize, bytes: &[u8]) -> Tensor {
    CpuBackend.upload_quant(&[n_out, N_IN], dtype, bytes).unwrap()
}

/// Counts the test as skipped where no type is stored in groups: what follows then runs the
/// GGUF rows against themselves.
fn note_without_groups() {
    if TYPES.iter().all(|t| layout::of_type(t.ggml_id()).is_none()) {
        crate::skip_test("no weight is stored in groups here; only GGUF rows ran");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn groups_start_on_a_line_and_give_back_any_rows_with_a_padded_last_group() {
    fn no_dot(_: &[u8], _: &[crate::simd::act::BlockQ8K], _: &mut [f32; LAYOUT_ROWS]) {}
    static KERNELS: [LayoutKernel; 3] = [
        LayoutKernel { layout: &Q4_K, write: Q4_K.write, dot: LayoutDot::Q8K(no_dot), dot_ahead: LayoutDot::Q8K(no_dot) },
        LayoutKernel { layout: &Q6_K, write: Q6_K.write, dot: LayoutDot::Q8K(no_dot), dot_ahead: LayoutDot::Q8K(no_dot) },
        LayoutKernel { layout: &Q8_0, write: Q8_0.write, dot: LayoutDot::Q8K(no_dot), dot_ahead: LayoutDot::Q8K(no_dot) },
    ];
    for (kernel, dtype) in KERNELS.iter().zip(TYPES) {
        for n in [16, 17, 31, 48, 49] {
            let bytes = gguf(dtype, n, 3);
            let w = Interleaved::new(kernel, &bytes, n, N_IN / kernel.layout.block_elems).unwrap();
            let row = w.row_bytes();
            assert_eq!((w.n_rows(), w.n_bytes()), (n, n.next_multiple_of(16) * row), "{dtype:?}");
            assert_eq!(w.group(0).as_ptr() as usize % LINE, 0);
            for rows in [0..n, n - 1..n, 3..n - 2, 5..5] {
                let mut out = vec![0x77; rows.len() * row];
                w.copy_rows(rows.clone(), &mut out);
                assert_eq!(out, &bytes[rows.start * row..rows.end * row], "{dtype:?} {rows:?} of {n}");
            }
            // In memory that is not zeros, every byte of every group is written.
            let spare = vec![0xAB; w.n_bytes() + LINE];
            let memory = spare.as_ptr();
            let again = Interleaved::new_in(spare, kernel, &bytes, n, N_IN / kernel.layout.block_elems).unwrap();
            assert_eq!(again.groups(), w.groups(), "{dtype:?} of {n}, in a spare one's memory");
            assert_eq!(again.into_memory().as_ptr(), memory);
        }
    }
}

#[test]
fn regression_owned_uploads_preserve_layout_validation_and_exact_storage() {
    let shape = [17, N_IN];
    for dtype in TYPES {
        let rows = gguf(dtype, shape[0], 4);
        let owned = CpuBackend.upload_quant_vec(&shape, dtype, rows.clone()).unwrap();
        assert_eq!(matches!(&owned.storage, Storage::Interleaved(_)), layout::of_type(dtype.ggml_id()).is_some());
        assert_eq!(owned.packed_bytes().unwrap().as_ref(), rows.as_slice());
        let start = rows.as_ptr();
        let table = CpuBackend.upload_table_vec(&shape, dtype, rows).unwrap();
        let Storage::Quant { bytes, .. } = &table.storage else { panic!("table was reordered") };
        assert_eq!(bytes.as_ptr(), start);
    }
    // Retaining the whole allocation for a short slice would inflate resident memory.
    let mut oversized = Vec::with_capacity(4096);
    oversized.extend_from_slice(&[1, 2]);
    let small = CpuBackend.upload_quant_vec(&[1, 1], DType::F16, oversized).unwrap();
    let Storage::Quant { bytes, .. } = &small.storage else { unreachable!() };
    assert_eq!(bytes.as_slice(), &[1, 2]);
    assert_eq!(bytes.capacity(), 2);
    assert!(CpuBackend.upload_quant_vec(&shape, DType::Q4_K, vec![0; 3]).is_err());
    assert!(CpuBackend.upload_table_vec(&shape, DType::Q8_0, vec![0; 3]).is_err());
    assert!(CpuBackend.upload_quant_vec(&[1], DType::F32, vec![0; 4]).is_err());
}

#[test]
fn a_weight_is_interleaved_only_where_it_fills_a_group_of_whole_blocks() {
    note_without_groups();
    for dtype in TYPES {
        let have = layout::of_type(dtype.ggml_id()).is_some();
        let stored = |n| matches!(upload(dtype, n, &gguf(dtype, n, 4)).storage, Storage::Interleaved(_));
        assert_eq!((stored(16), stored(17), stored(15)), (have, have, false), "{dtype:?}");
        let flat = CpuBackend.upload_quant(&[2, 16, N_IN], dtype, &gguf(dtype, 32, 4)).unwrap();
        assert!(!matches!(flat.storage, Storage::Interleaved(_)), "only a matrix");
    }
    assert!(!matches!(upload(DType::Q5_K, 32, &gguf(DType::Q5_K, 32, 4)).storage, Storage::Interleaved(_)));
    let cache = CpuBackend.alloc(&[64, 1, N_IN], DType::Q8_0).unwrap();
    assert!(matches!(cache.storage, Storage::Quant { .. }), "a cache keeps its rows");
}

#[test]
fn regression_a_tied_embedding_reads_its_rows_out_of_every_group() {
    note_without_groups();
    // regression: a tied output head is interleaved and `get_rows` looks tokens up in it,
    // the last ones in a padded group.
    for dtype in TYPES {
        let (n, bytes) = (49, gguf(dtype, 49, 5));
        let (ty, w) = (lookup_type(dtype.ggml_id()).unwrap(), upload(dtype, n, &bytes));
        let mut want = vec![0.0; n * N_IN];
        dequant_tensor(ty, &bytes, &mut want).unwrap();
        let ids = [48, 0, 15, 16, 47, 7];
        let got = CpuBackend.get_rows(&w, &ids).unwrap();
        for (g, &id) in got.as_f32().unwrap().chunks_exact(N_IN).zip(&ids) {
            assert_eq!(bits(g), bits(&want[id as usize * N_IN..][..N_IN]), "{dtype:?} row {id}");
        }
        assert!(CpuBackend.get_rows(&w, &[49]).is_err(), "the padding is not a row");
        assert_eq!(bits(CpuBackend.dequant(&w).unwrap().as_f32().unwrap()), bits(&want), "{dtype:?} dequant");
        assert_eq!(w.packed_bytes().unwrap(), &bytes[..], "{dtype:?}");
        assert!(w.packed_rows(48..50).is_err());
    }
    assert!(Tensor::f32(vec![2, 2], vec![0.0; 4]).packed_rows(0..1).is_err(), "F32 has no packed rows");
}

/// `w · x` at one token, from the rows alone: 15 rows at most are never interleaved.
fn by_gguf_rows(dtype: DType, bytes: &[u8], n: usize, x: &[f32]) -> Vec<u32> {
    let (row, x) = (bytes.len() / n, Tensor::f32(vec![1, N_IN], x.to_vec()));
    let part = |b: &[u8]| {
        let w = upload(dtype, b.len() / row, b);
        assert!(matches!(w.storage, Storage::Quant { .. }));
        bits(CpuBackend.matmul_q(&w, &x).unwrap().as_f32().unwrap())
    };
    bytes.chunks(15 * row).flat_map(part).collect()
}

#[test]
fn regression_an_interleaved_weight_gives_the_gguf_rows_bits_at_every_batch_and_thread_count() {
    note_without_groups();
    // One token (the group kernel), short batches (it, token by token) and long ones (GGUF
    // rows from scratch, repacked), with the fused epilogues, on 16k + 1 rows.
    let (n, t) = (16 * 9 + 1, 40);
    let xs = synthetic_floats(t * N_IN, 8);
    for dtype in TYPES {
        let (a, b) = (gguf(dtype, n, 6), gguf(dtype, n, 7));
        let (gate, up) = (upload(dtype, n, &a), upload(dtype, n, &b));
        let rows = |bytes: &[u8]| -> Vec<Vec<u32>> { xs.chunks_exact(N_IN).map(|x| by_gguf_rows(dtype, bytes, n, x)).collect() };
        let (want, want_up) = (rows(&a), rows(&b));
        for threads in [1, 2, 3, 4] {
            par::on_threads(threads, || {
                for t in [1, 2, 5, 8, 12, 17, t] {
                    let case = format!("{dtype:?} {t} tokens {threads} threads");
                    let x = Tensor::f32(vec![t, N_IN], xs[..t * N_IN].to_vec());
                    let got = CpuBackend.matmul_q(&gate, &x).unwrap();
                    assert_eq!(bits(got.as_f32().unwrap()), want[..t].concat(), "{case}");
                    let r = Tensor::f32(vec![t, n], synthetic_floats(t * n, 9));
                    let sum = CpuBackend.matmul_add(&gate, &x, &r).unwrap();
                    assert_eq!(bits(sum.as_f32().unwrap()), bits(CpuBackend.add(&r, &got).unwrap().as_f32().unwrap()), "{case} add");
                    let up_y = Tensor::f32(vec![t, n], want_up[..t].concat().iter().map(|&b| f32::from_bits(b)).collect());
                    let ffn = CpuBackend.matmul_swiglu(&gate, &up, &x).unwrap();
                    assert_eq!(bits(ffn.as_f32().unwrap()), bits(CpuBackend.swiglu(&got, &up_y).unwrap().as_f32().unwrap()), "{case} swiglu");
                }
            });
        }
    }
}

#[test]
fn regression_fused_groups_match_decode_across_the_amx_boundary() {
    // The long and short kernels need different token panels on AMX hosts. A partial
    // last group must write only its own rows into the task's second-product buffer.
    note_without_groups();
    let n = 65;
    let gate = upload(DType::Q4_K, n, &gguf(DType::Q4_K, n, 21));
    let bytes = gguf(DType::Q6_K, n, 22);
    let up = upload(DType::Q6_K, n, &bytes);
    let table = CpuBackend.upload_table(&[n, N_IN], DType::Q6_K, &bytes).unwrap();
    let xs = synthetic_floats(129 * N_IN, 23);
    let fused = |up: &Tensor, values: &[f32]| {
        let x = Tensor::f32(vec![values.len() / N_IN, N_IN], values.to_vec());
        bits(CpuBackend.matmul_swiglu(&gate, up, &x).unwrap().as_f32().unwrap())
    };
    let decoded: Vec<_> = xs.chunks_exact(N_IN).flat_map(|x| fused(&up, x)).collect();
    for threads in [1, 4] {
        par::on_threads(threads, || {
            for t in [127, 128, 129] {
                for second in [&up, &table] {
                    let got = fused(second, &xs[..t * N_IN]);
                    assert_eq!(got, decoded[..t * n], "{t} tokens, {threads} threads");
                }
            }
        });
    }
}

#[test]
fn regression_a_table_keeps_its_gguf_rows_and_pairs_with_an_interleaved_weight() {
    note_without_groups();
    // A gate in groups and an up in GGUF rows share one region: the same bits as the pair
    // stored one way, decoded, token by token and repacked.
    let (n, t_max) = (49, 70);
    let xs = synthetic_floats(t_max * N_IN, 10);
    for dtype in TYPES {
        let (a, b) = (gguf(dtype, n, 11), gguf(dtype, n, 12));
        let table = |bytes: &[u8]| CpuBackend.upload_table(&[n, N_IN], dtype, bytes).unwrap();
        let (gate, up, gate_rows, up_rows) = (upload(dtype, n, &a), upload(dtype, n, &b), table(&a), table(&b));
        for w in [&gate_rows, &up_rows] {
            assert!(matches!(w.storage, Storage::Quant { .. }), "{dtype:?}");
        }
        for t in [1, 3, 8, 16, 33, t_max] {
            let x = Tensor::f32(vec![t, N_IN], xs[..t * N_IN].to_vec());
            let ffn = |g: &Tensor, u: &Tensor| bits(CpuBackend.matmul_swiglu(g, u, &x).unwrap().as_f32().unwrap());
            let want = ffn(&gate_rows, &up_rows);
            for (g, u) in [(&gate, &up_rows), (&gate_rows, &up), (&gate, &up)] {
                assert_eq!(ffn(g, u), want, "{dtype:?} {t} tokens");
            }
        }
    }
    assert!(CpuBackend.upload_table(&[2, N_IN], DType::Q8_0, &[0; 3]).is_err(), "a wrong byte count");
}
