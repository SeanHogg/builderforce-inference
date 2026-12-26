//! Native tests of the dispatch tables, plus the shared "kernel table vs scalar
//! reference" check the per-arch modules ([`super::x86`], [`super::neon`]) run.

use super::*;
use bfi_gguf::{
    dequant_tensor, lookup_type, quantize_row_q1_0, synthetic_blocks, synthetic_floats as floats,
};

fn q1_0_row(n_blocks: usize, seed: u32) -> Vec<u8> {
    let w = floats(n_blocks * 128, seed);
    let mut row = vec![0u8; n_blocks * Q1_0_BLOCK_BYTES];
    for (b, blk) in row.chunks_exact_mut(Q1_0_BLOCK_BYTES).enumerate() {
        quantize_row_q1_0(&w[b * 128..(b + 1) * 128], blk);
    }
    row
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
}

/// `|got − want| ≤ 1e-5 · max(Σ|terms|, 1)`: relative to the dot's magnitude, the
/// bound any summation order (and FMA) respects.
fn within(got: f32, want: f32, magnitude: f32) -> bool {
    (got - want).abs() <= 1e-5 * magnitude.max(1.0)
}

/// The reference row dot: the registry's per-block `vec_dot`, summed block by block.
fn reference_row(type_id: u32, row: &[u8], x: &[f32]) -> f32 {
    let ty = lookup_type(type_id).unwrap();
    let vd = ty
        .vec_dot
        .expect("row-kernel types have a reference vec_dot");
    row.chunks_exact(ty.block_bytes)
        .enumerate()
        .map(|(b, blk)| vd(blk, &x[b * ty.block_elems..(b + 1) * ty.block_elems]))
        .sum()
}

/// `Σ|w·x|` of the dequantized row.
fn magnitude(type_id: u32, row: &[u8], x: &[f32]) -> f32 {
    let ty = lookup_type(type_id).unwrap();
    let mut w = vec![0.0f32; row.len() / ty.block_bytes * ty.block_elems];
    dequant_tensor(ty, row, &mut w).unwrap();
    w.iter().zip(x).map(|(a, b)| (a * b).abs()).sum()
}

/// The reference `axpy` of `level`: fused where the CPU level includes the instruction.
fn reference_axpy(level: SimdLevel, out: &mut [f32], w: f32, x: &[f32]) {
    match level {
        SimdLevel::Scalar | SimdLevel::Simd128 => scalar_axpy(out, w, x),
        SimdLevel::Avx2Fma | SimdLevel::Neon => out.iter_mut().zip(x).for_each(|(o, &v)| *o = f32::mul_add(w, v, *o)),
    }
}

/// Every kernel of `k` against its scalar reference: f32 dot over odd lengths, `axpy`
/// bit for bit against its level's ([`reference_axpy`]), each row kernel over 1..17 blocks.
pub(super) fn assert_row_kernels_match_reference(k: &Kernels) {
    let name = k.level.name();
    for n in [0, 1, 3, 7, 8, 9, 31, 32, 33, 127, 128, 129, 1031, 4096] {
        let (a, b) = (floats(n, 1), floats(n, 2));
        let mag: f32 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
        let (want, got) = (scalar_dot_f32(&a, &b), (k.dot_f32)(&a, &b));
        assert!(
            within(got, want, mag),
            "{name} dot_f32 n={n}: {want} vs {got}"
        );
        let mut o1 = floats(n, 3);
        let mut o2 = o1.clone();
        (k.axpy)(&mut o1, -0.37, &a);
        reference_axpy(k.level, &mut o2, -0.37, &a);
        assert_eq!(o1, o2, "{name} axpy n={n} is element-wise: bit-identical");
    }
    for &(id, row_dot) in k.rows {
        let ty = lookup_type(id).unwrap();
        for (i, blocks) in [1usize, 2, 3, 16, 17].into_iter().enumerate() {
            let row = synthetic_blocks(id, blocks, 40 + i as u32).unwrap();
            let x = floats(blocks * ty.block_elems, 50 + i as u32);
            let (want, got) = (reference_row(id, &row, &x), row_dot(&row, &x));
            let mag = magnitude(id, &row, &x);
            assert!(
                within(got, want, mag),
                "{name} {} blocks={blocks}: {want} vs {got} (|·| {mag})",
                ty.name
            );
        }
    }
}

#[test]
fn lane_twins_match_the_sequential_references() {
    for n in [0, 1, 3, 4, 7, 128, 129, 2048] {
        let (a, b) = (floats(n, 1), floats(n, 2));
        let (want, got) = (scalar_dot_f32(&a, &b), lanes::dot_f32(&a, &b));
        assert!(close(want, got), "dot n={n}: {want} vs {got}");
    }
    for blocks in [1, 2, 16, 32] {
        let (row, x) = (q1_0_row(blocks, 3), floats(blocks * 128, 4));
        let (want, got) = (scalar_dot_q1_0_row(&row, &x), lanes::dot_q1_0_row(&row, &x));
        assert!(close(want, got), "q1_0 blocks={blocks}: {want} vs {got}");
    }
}

#[test]
fn sign_flip_is_exact_negation_of_clear_bits() {
    assert_eq!(SIGN_FLIP[0xFF], [0; 8]);
    assert_eq!(SIGN_FLIP[0x00], [0x8000_0000; 8]);
    assert_eq!(SIGN_FLIP[0b0000_0101][0], 0);
    assert_eq!(SIGN_FLIP[0b0000_0101][1], 0x8000_0000);
    let v = 0.375f32;
    assert_eq!(f32::from_bits(v.to_bits() ^ 0x8000_0000), -v);
}

#[test]
fn dispatch_matches_the_active_path() {
    // The scalar table IS the sequential references (bit for bit); a SIMD table equals
    // them to float rounding. `axpy` is element-wise: its level's reference, bit for bit.
    let (a, b) = (floats(515, 5), floats(515, 6));
    let (row, x) = (q1_0_row(16, 7), floats(16 * 128, 8));
    let mut o1 = floats(515, 9);
    let mut o2 = o1.clone();
    axpy(&mut o1, 0.3, &a);
    reference_axpy(level(), &mut o2, 0.3, &a);
    assert_eq!(o1, o2, "axpy is element-wise: its level's reference");
    if level() == SimdLevel::Scalar {
        assert_eq!(dot_f32(&a, &b).to_bits(), scalar_dot_f32(&a, &b).to_bits());
        assert_eq!(
            dot_q1_0_row(&row, &x).to_bits(),
            scalar_dot_q1_0_row(&row, &x).to_bits()
        );
    } else {
        let mag: f32 = a.iter().zip(&b).map(|(p, q)| (p * q).abs()).sum();
        assert!(within(dot_f32(&a, &b), scalar_dot_f32(&a, &b), mag));
        let mag = magnitude(bfi_gguf::TYPE_Q1_0, &row, &x);
        assert!(within(
            dot_q1_0_row(&row, &x),
            scalar_dot_q1_0_row(&row, &x),
            mag
        ));
    }
}

#[test]
fn regression_forced_scalar_table_reproduces_the_pre_simd_bits() {
    // regression: native dispatch used to BE the scalar code; `BFI_SIMD=scalar` must
    // still reproduce those exact bits (the pre-SIMD formulas, inlined here).
    assert!(std::ptr::eq(select(true), scalar_kernels()));
    let k = scalar_kernels();
    assert_eq!(k.level, SimdLevel::Scalar);
    for n in [1, 7, 515, 4096] {
        let (a, b) = (floats(n, 21), floats(n, 22));
        let old: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert_eq!((k.dot_f32)(&a, &b).to_bits(), old.to_bits(), "n={n}");
    }
    let (row, x) = (q1_0_row(16, 23), floats(16 * 128, 24));
    let mut old = 0.0f32;
    for (b, blk) in row.chunks_exact(18).enumerate() {
        old += bfi_gguf::vec_dot_q1_0(blk, &x[b * 128..(b + 1) * 128]);
    }
    let (_, q1) = k
        .rows
        .iter()
        .find(|(id, _)| *id == bfi_gguf::TYPE_Q1_0)
        .unwrap();
    assert_eq!(q1(&row, &x).to_bits(), old.to_bits());
}

#[test]
fn bfi_simd_scalar_is_the_only_override() {
    assert!(forces_scalar(Some("scalar")));
    assert!(forces_scalar(Some(" SCALAR ")));
    assert!(!forces_scalar(None));
    assert!(!forces_scalar(Some("avx2")));
    assert!(!forces_scalar(Some("")));
}

#[test]
fn level_names_are_stable() {
    let names: Vec<_> = [
        SimdLevel::Scalar,
        SimdLevel::Simd128,
        SimdLevel::Avx2Fma,
        SimdLevel::Neon,
    ]
    .into_iter()
    .map(SimdLevel::name)
    .collect();
    assert_eq!(names, ["scalar", "simd128", "avx2-fma", "neon"]);
    assert!(names.contains(&level().name()));
}

#[test]
fn scalar_and_active_tables_match_the_references() {
    assert_row_kernels_match_reference(scalar_kernels());
    assert_row_kernels_match_reference(kernels());
    for (id, _) in kernels().rows {
        assert!(row_dot(*id).is_some());
    }
    assert!(
        row_dot(bfi_gguf::TYPE_PQ2_0).is_none(),
        "PQ2_0 stays on its registry vec_dot (Phase 2)"
    );
}

/// One matrix-vector product through table `k`: its row kernel for the type when it has
/// one, else the registry `vec_dot` block by block (what `cpu::matmul` runs).
fn gemv_via(k: &Kernels, id: u32, w: &[u8], row_bytes: usize, x: &[f32]) -> Vec<f32> {
    let kernel = k.rows.iter().find(|(t, _)| *t == id).map(|&(_, f)| f);
    w.chunks_exact(row_bytes)
        .map(|row| kernel.map_or_else(|| reference_row(id, row, x), |f| f(row, x)))
        .collect()
}

/// The pre-port engine: dequantize each row to f32, then the sequential f32 dot.
fn gemv_old(id: u32, w: &[u8], row_bytes: usize, x: &[f32]) -> Vec<f32> {
    let ty = lookup_type(id).unwrap();
    let mut wf = vec![0.0f32; x.len()];
    w.chunks_exact(row_bytes)
        .map(|row| {
            dequant_tensor(ty, row, &mut wf).unwrap();
            scalar_dot_f32(&wf, x)
        })
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(0, |best, (i, &x)| if x > v[best] { i } else { best })
}

#[test]
fn simd_scalar_and_old_engine_agree_on_random_matrices() {
    // Parity with the pre-port engine is within float tolerance, NOT bit for bit: the
    // fused K-quant dots and SIMD sums reorder the float math. What must hold is every
    // output within rounding of the dequant→dot result and the same argmax per vector.
    const N_OUT: usize = 64;
    const K: usize = 1024;
    for id in [
        bfi_gguf::TYPE_Q4_K,
        bfi_gguf::TYPE_Q6_K,
        bfi_gguf::TYPE_Q8_0,
    ] {
        let ty = lookup_type(id).unwrap();
        let row_bytes = K / ty.block_elems * ty.block_bytes;
        let w = synthetic_blocks(id, N_OUT * K / ty.block_elems, 60).unwrap();
        for seed in 0..6 {
            let x = floats(K, 70 + seed);
            let simd = gemv_via(kernels(), id, &w, row_bytes, &x);
            let scalar = gemv_via(scalar_kernels(), id, &w, row_bytes, &x);
            let old = gemv_old(id, &w, row_bytes, &x);
            for (o, row) in w.chunks_exact(row_bytes).enumerate() {
                let mag = magnitude(id, row, &x);
                assert!(
                    within(simd[o], old[o], mag),
                    "{} x{seed} row {o}: simd {} vs old {}",
                    ty.name,
                    simd[o],
                    old[o]
                );
                assert!(
                    within(scalar[o], old[o], mag),
                    "{} x{seed} row {o}: scalar {} vs old {}",
                    ty.name,
                    scalar[o],
                    old[o]
                );
            }
            let want = argmax(&old);
            assert_eq!(argmax(&simd), want, "{} x{seed}: SIMD argmax", ty.name);
            assert_eq!(argmax(&scalar), want, "{} x{seed}: scalar argmax", ty.name);
        }
    }
}

#[test]
fn regression_every_native_axpy_is_fused_and_the_portable_one_is_not() {
    // regression: the native tables multiplied, then added. (1 + 2^-12)² - (1 + 2^-11) is
    // 2^-24 fused; rounding the product first loses it.
    let x = 1.0 + 2.0f32.powi(-12);
    let o = -(1.0 + 2.0f32.powi(-11));
    for n in 1..=40 {
        let mut out = vec![o; n];
        axpy(&mut out, x, &vec![x; n]);
        let want = if matches!(level(), SimdLevel::Scalar | SimdLevel::Simd128) { 0.0 } else { 2.0f32.powi(-24) };
        assert_eq!(out, vec![want; n], "{}", level().name());
    }
}
