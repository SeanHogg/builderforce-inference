//! `bfi bench-kernel` — GEMV / small-GEMM timing through `Backend::matmul_q` for every
//! weight type the CPU backend runs, plus the fused PQ2_0 / PTQ1_0 reference GEMV (PRD M1).
//!
//! Compiles without a GGUF on disk: omit `--gguf` and a synthetic matrix of `--dtype`
//! is generated from deterministic pseudo-random values. `--tokens N` is the timed
//! activation shape (1 = decode); `--prefill P` adds a second, prefill-shaped timing.
//!
//! Output is `key=value` lines (`format=bfi-bench-kernel/2`). /2 over /1: every dtype is
//! timed through the backend, `simd=` / `threads=` / `backend_tokens=` / `backend_tok_s=`
//! / `prefill_*` are new, and the GGUF table times through the backend, not the fused path.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use bfi_core::{fused_gemv_pq2_0, fused_gemv_ptq1_0, Backend, CpuBackend, DType, Tensor};
use bfi_gguf::{lookup_type, synthetic_blocks, synthetic_floats as activations, GgufFile};

const SYNTH_LAYERS: usize = 48;
const SYNTH_GEMV_PER_LAYER: usize = 7;
/// Synthetic dtypes, as `--dtype` spells them.
pub const SYNTH_DTYPES: &[&str] = &["pq2", "ptq1", "q1_0", "q8_0", "q4_k", "q5_k", "q6_k"];

/// `bfi bench-kernel` arguments.
#[derive(Debug, Clone)]
pub struct KernelBench {
    pub gguf: Option<PathBuf>,
    pub n_out: usize,
    pub n_in: usize,
    pub iters: usize,
    pub dtype: String,
    pub tokens: usize,
    pub prefill: Option<usize>,
}

pub fn run(args: KernelBench) -> Result<()> {
    // The CPU kernels, explicitly: a GPU backend's matmul_q is async-dispatched and would
    // need a device sync to time honestly.
    let backend = CpuBackend;
    let iters = args.iters.max(1);
    let tokens = args.tokens.max(1);
    let prefill = args.prefill.filter(|&p| p > 0);
    println!("format=bfi-bench-kernel/2");
    println!("backend={}", backend.name());
    println!("simd={}", bfi_core::simd_level().name());
    println!("threads={}", bfi_core::current_threads());
    println!("iters={iters}");
    match &args.gguf {
        Some(path) => run_gguf(&backend, path, iters, tokens, prefill),
        None => run_synthetic(&backend, &args, iters, tokens, prefill),
    }
}

fn run_synthetic(
    backend: &dyn Backend,
    args: &KernelBench,
    iters: usize,
    tokens: usize,
    prefill: Option<usize>,
) -> Result<()> {
    let (n_out, n_in) = (args.n_out, args.n_in);
    let kind = parse_dtype(&args.dtype)?;
    let block = lookup_type(kind.ggml_id())
        .context("dtype not in the registry")?
        .block_elems;
    if n_in == 0 || n_out == 0 || n_in % block != 0 {
        bail!("synthetic GEMV needs n_out>0 and n_in a multiple of {block}, got {n_out}x{n_in}");
    }
    let bytes = synthetic_weights(kind, n_out, n_in);
    println!("source=synthetic");
    println!("dtype={kind:?}");
    println!("n_out={n_out}");
    println!("n_in={n_in}");
    println!("hidden={n_in}");
    println!("layers={SYNTH_LAYERS}");
    println!("gemv_per_layer={SYNTH_GEMV_PER_LAYER}");
    if matches!(kind, DType::PQ2_0 | DType::PTQ1_0) {
        time_fused(kind, &bytes, n_out, n_in, iters)?;
    }
    let w = backend.upload_quant(&[n_out, n_in], kind, &bytes)?;
    let per_token = (SYNTH_LAYERS * SYNTH_GEMV_PER_LAYER) as f64;
    let secs = time_matmul(backend, &w, n_in, tokens, iters)?;
    println!("backend_tokens={tokens}");
    println!("backend_matmul_us={:.1}", secs * 1e6);
    println!("backend_gemv_s={:.4}", rate(secs));
    println!(
        "backend_tok_s={:.4}",
        tokens as f64 * rate(secs) / per_token
    );
    if let Some(p) = prefill {
        let secs = time_matmul(backend, &w, n_in, p, iters)?;
        println!("prefill_tokens={p}");
        println!("prefill_matmul_us={:.1}", secs * 1e6);
        println!("prefill_tok_s={:.4}", p as f64 * rate(secs) / per_token);
    }
    Ok(())
}

/// The fused PQ2_0 / PTQ1_0 reference GEMV (`gemv_us` / `gemv_s` / `tok_s`, as in /1).
fn time_fused(kind: DType, bytes: &[u8], n_out: usize, n_in: usize, iters: usize) -> Result<()> {
    let x = activations(n_in, 3);
    let gemv = |b: &[u8]| -> Result<Vec<f32>> {
        match kind {
            DType::PQ2_0 => fused_gemv_pq2_0(b, &x, n_out, n_in),
            _ => fused_gemv_ptq1_0(b, &x, n_out, n_in),
        }
    };
    let _ = gemv(bytes)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(gemv(bytes)?);
    }
    let secs = t0.elapsed().as_secs_f64() / iters as f64;
    println!("gemv_s={:.4}", rate(secs));
    println!("gemv_us={:.1}", secs * 1e6);
    println!(
        "tok_s={:.4}",
        rate(secs) / (SYNTH_LAYERS * SYNTH_GEMV_PER_LAYER) as f64
    );
    Ok(())
}

fn run_gguf(
    backend: &dyn Backend,
    path: &Path,
    iters: usize,
    tokens: usize,
    prefill: Option<usize>,
) -> Result<()> {
    let file = GgufFile::open(path).with_context(|| format!("open {}", path.display()))?;
    let header = file.header();
    println!("source={}", path.display());
    println!("arch={}", header.architecture().unwrap_or("-"));
    println!("model={}", header.name().unwrap_or("-"));
    println!("layers={}", header.arch_u64("block_count").unwrap_or(0));
    println!(
        "hidden={}",
        header.arch_u64("embedding_length").unwrap_or(0)
    );
    println!("backend_tokens={tokens}");
    // A separate output head means token_embd is only a row lookup, never a GEMV.
    let has_output = header.tensors.iter().any(|t| t.name == "output.weight");

    let (mut total_s, mut total_prefill_s, mut n_timed) = (0.0f64, 0.0f64, 0usize);
    let prefill_col = if prefill.is_some() {
        "\tprefill_us"
    } else {
        ""
    };
    println!("tensor\tdtype\tn_out\tn_in\tmatmul_us\tgemv_s{prefill_col}");
    for t in &header.tensors {
        if t.dims.len() != 2 || (has_output && t.name == "token_embd.weight") {
            continue;
        }
        let (Some(dtype), Some(ty)) = (DType::from_ggml(t.ggml_type), lookup_type(t.ggml_type))
        else {
            continue;
        };
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        if n_in == 0 || n_in % ty.block_elems != 0 {
            continue;
        }
        let w = upload(backend, dtype, n_out, n_in, file.tensor_bytes(&t.name)?)?;
        let secs = time_matmul(backend, &w, n_in, tokens, iters)?;
        let mut line = format!(
            "{}\t{dtype:?}\t{n_out}\t{n_in}\t{:.1}\t{:.4}",
            t.name,
            secs * 1e6,
            rate(secs)
        );
        if let Some(p) = prefill {
            let ps = time_matmul(backend, &w, n_in, p, iters)?;
            line.push_str(&format!("\t{:.1}", ps * 1e6));
            total_prefill_s += ps;
        }
        println!("{line}");
        total_s += secs;
        n_timed += 1;
    }
    if n_timed == 0 {
        println!("note=no supported 2-D tensors; ran nothing");
        return Ok(());
    }
    // Attention, norms and the rest: a flat 10% on top of the GEMVs.
    let attn_s = total_s * 0.10;
    println!("tensors_timed={n_timed}");
    println!("sum_gemv_s={total_s:.6}");
    println!("attn_norm_est_s={attn_s:.6}");
    println!("tok_s={:.4}", tokens as f64 * rate(total_s + attn_s));
    if let Some(p) = prefill {
        println!("prefill_tokens={p}");
        println!("prefill_sum_s={total_prefill_s:.6}");
        println!(
            "prefill_tok_s={:.4}",
            p as f64 * rate(total_prefill_s * 1.10)
        );
    }
    Ok(())
}

fn upload(
    backend: &dyn Backend,
    dtype: DType,
    n_out: usize,
    n_in: usize,
    bytes: &[u8],
) -> Result<Tensor> {
    if dtype == DType::F32 {
        let f: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        return backend.upload_f32(&[n_out, n_in], &f);
    }
    backend.upload_quant(&[n_out, n_in], dtype, bytes)
}

/// Mean seconds per `matmul_q` of `w` with a `[tokens, n_in]` activation, after one warmup.
fn time_matmul(
    backend: &dyn Backend,
    w: &Tensor,
    n_in: usize,
    tokens: usize,
    iters: usize,
) -> Result<f64> {
    let x = Tensor::f32(vec![tokens, n_in], activations(tokens * n_in, 7));
    let _ = backend.matmul_q(w, &x)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(backend.matmul_q(w, &x)?);
    }
    Ok(t0.elapsed().as_secs_f64() / iters as f64)
}

fn rate(secs: f64) -> f64 {
    if secs > 0.0 {
        1.0 / secs
    } else {
        0.0
    }
}

pub fn parse_dtype(s: &str) -> Result<DType> {
    Ok(
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "pq2" | "pq2_0" => DType::PQ2_0,
            "ptq1" | "ptq1_0" => DType::PTQ1_0,
            "q1_0" | "q1" => DType::Q1_0,
            "q8_0" | "q8" => DType::Q8_0,
            "q4_k" => DType::Q4_K,
            "q5_k" => DType::Q5_K,
            "q6_k" => DType::Q6_K,
            other => bail!(
                "dtype must be one of {}, got {other}",
                SYNTH_DTYPES.join(", ")
            ),
        },
    )
}

/// `n_out × n_in` weights of `kind`: bfi-gguf's deterministic synthetic blocks
/// (random packed bits, finite f16 scales).
pub fn synthetic_weights(kind: DType, n_out: usize, n_in: usize) -> Vec<u8> {
    let ty = lookup_type(kind.ggml_id()).expect("synthetic dtype is registered");
    synthetic_blocks(ty.id, n_out * n_in / ty.block_elems, 11)
        .expect("synthetic dtypes are block types")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_synthetic_dtype_parses_and_builds_weights_of_the_right_size() {
        for name in SYNTH_DTYPES {
            let kind = parse_dtype(name).unwrap();
            let ty = lookup_type(kind.ggml_id()).unwrap();
            let bytes = synthetic_weights(kind, 2, 256);
            assert_eq!(
                bytes.len(),
                2 * 256 / ty.block_elems * ty.block_bytes,
                "{name}"
            );
            let mut out = vec![0.0f32; 512];
            bfi_gguf::dequant_tensor(ty, &bytes, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{name}");
        }
        assert!(parse_dtype("q2_k").is_err());
        assert_eq!(parse_dtype("PQ2_0").unwrap(), DType::PQ2_0);
        assert_eq!(parse_dtype("Q4-K").unwrap(), DType::Q4_K);
    }

    #[test]
    fn synthetic_weights_are_deterministic() {
        assert_eq!(
            synthetic_weights(DType::Q4_K, 3, 256),
            synthetic_weights(DType::Q4_K, 3, 256)
        );
        assert_eq!(
            synthetic_weights(DType::Q1_0, 2, 128),
            synthetic_weights(DType::Q1_0, 2, 128)
        );
    }
}
