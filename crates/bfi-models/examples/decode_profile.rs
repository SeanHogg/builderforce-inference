//! Per-op decode profile: `cargo run --release -p bfi-models --example decode_profile -- <gguf> [n_decode] [n_prompt]`.
//!
//! Wraps the CPU backend in a timer that adds up the wall time of every backend call by
//! op (matmuls keyed by their `[n_out, n_in]`), prefills a prompt (4 tokens, or `n_prompt`
//! to decode at depth; `BFI_KV_TYPE` picks the cache format), then times
//! `n_decode` single-token forwards. "outside the backend" is the forward's wall time
//! minus every timed op: the model's own copies (residual clones, KV prefix copies,
//! reshapes, the logits row). Also prints the cost of one empty parallel region on each
//! pool, through the same `par::for_each_task` the kernels call: the spinning team, which
//! runs every region of a decode step, and rayon, which runs a prefill's. (It used to
//! time only a rayon fork-join and call it "empty fork-join", a cost no decode region
//! pays.) Then the greedy sampler's full-vocab copies, so the synchronisation and logits
//! overheads can be read against the per-token time. A matmul row's GB/s is the weight
//! bytes it streamed over its time, to compare with the runner's memory bandwidth.
//!
//! `n_decode` 0 profiles the PREFILL instead: `n_prompt` tokens (512 by default) in one
//! forward from an empty cache, [`PREFILL_REPS`] times after one untimed run, as the same
//! table in ms per prefill.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bfi_core::{Backend, CpuBackend, DType, GatedDeltaParams, KeyWindow, RopeParams, Storage, Tensor};

struct Timed {
    inner: CpuBackend,
    /// op -> (total time, calls, weight bytes read over all calls).
    ops: Mutex<BTreeMap<String, (Duration, u64, u64)>>,
}

/// Bytes of a weight tensor as stored (what one matmul streams from memory).
fn weight_bytes(w: &Tensor) -> u64 {
    match &w.storage {
        Storage::F32(v) => (v.len() * 4) as u64,
        Storage::Quant { bytes, .. } => bytes.len() as u64,
    }
}

impl Timed {
    fn time<R>(&self, op: impl Into<String>, f: impl FnOnce() -> R) -> R {
        self.time_w(op, 0, f)
    }

    /// `time`, also adding the weight bytes the op reads (for the GB/s column).
    fn time_w<R>(&self, op: impl Into<String>, bytes: u64, f: impl FnOnce() -> R) -> R {
        let t0 = Instant::now();
        let r = f();
        let dt = t0.elapsed();
        let mut ops = self.ops.lock().unwrap();
        let e = ops.entry(op.into()).or_default();
        e.0 += dt;
        e.1 += 1;
        e.2 += bytes;
        r
    }
}

type R<T> = anyhow::Result<T>;

impl Backend for Timed {
    fn name(&self) -> &str {
        "cpu-timed"
    }
    fn alloc(&self, shape: &[usize], dtype: DType) -> R<Tensor> {
        self.inner.alloc(shape, dtype)
    }
    fn upload_f32(&self, shape: &[usize], data: &[f32]) -> R<Tensor> {
        self.inner.upload_f32(shape, data)
    }
    fn upload_quant(&self, shape: &[usize], dtype: DType, bytes: &[u8]) -> R<Tensor> {
        self.inner.upload_quant(shape, dtype, bytes)
    }
    fn dequant(&self, t: &Tensor) -> R<Tensor> {
        self.inner.dequant(t)
    }
    fn matmul_q(&self, w: &Tensor, x: &Tensor) -> R<Tensor> {
        let op = format!("matmul {:?} {:?}", w.dtype, w.shape);
        self.time_w(op, weight_bytes(w), || self.inner.matmul_q(w, x))
    }
    fn rms_norm(&self, x: &Tensor, w: &Tensor, eps: f32) -> R<Tensor> {
        self.time("rms_norm", || self.inner.rms_norm(x, w, eps))
    }
    fn rope(&self, x: &mut Tensor, pos: &[i32], p: &RopeParams) -> R<()> {
        self.time("rope", || self.inner.rope(x, pos, p))
    }
    fn softmax_inplace(&self, x: &mut Tensor) -> R<()> {
        self.time("softmax", || self.inner.softmax_inplace(x))
    }
    fn silu(&self, x: &Tensor) -> R<Tensor> {
        self.time("silu", || self.inner.silu(x))
    }
    fn swiglu(&self, g: &Tensor, u: &Tensor) -> R<Tensor> {
        self.time("swiglu", || self.inner.swiglu(g, u))
    }
    fn sigmoid(&self, x: &Tensor) -> R<Tensor> {
        self.time("sigmoid", || self.inner.sigmoid(x))
    }
    fn softplus(&self, x: &Tensor) -> R<Tensor> {
        self.time("softplus", || self.inner.softplus(x))
    }
    fn l2_norm(&self, x: &Tensor, eps: f32) -> R<Tensor> {
        self.time("l2_norm", || self.inner.l2_norm(x, eps))
    }
    fn conv1d_causal(&self, x: Tensor, k: &Tensor, h: &mut Option<Tensor>) -> R<Tensor> {
        self.time("conv1d", || self.inner.conv1d_causal(x, k, h))
    }
    fn hadamard(&self, x: &mut Tensor, block: usize, signs: Option<&[f32]>, inverse: bool) -> R<()> {
        self.time("hadamard", || self.inner.hadamard(x, block, signs, inverse))
    }
    fn gated_delta_step(&self, p: GatedDeltaParams<'_>) -> R<Tensor> {
        self.time("gated_delta", || self.inner.gated_delta_step(p))
    }
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> R<Tensor> {
        self.time("attention", || self.inner.attention(q, k, v, causal))
    }
    fn add(&self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        self.time("add", || self.inner.add(a, b))
    }
    fn mul(&self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        self.time("mul", || self.inner.mul(a, b))
    }
    fn get_rows(&self, w: &Tensor, ids: &[i32]) -> R<Tensor> {
        self.time("get_rows", || self.inner.get_rows(w, ids))
    }
    fn matmul_many(&self, ws: &[&Tensor], x: &Tensor) -> R<Vec<Tensor>> {
        let shapes: Vec<_> = ws.iter().map(|w| (w.dtype, w.shape[0])).collect();
        let bytes = ws.iter().map(|w| weight_bytes(w)).sum();
        self.time_w(format!("matmul_many {shapes:?}"), bytes, || self.inner.matmul_many(ws, x))
    }
    fn matmul_swiglu(&self, g: &Tensor, u: &Tensor, x: &Tensor) -> R<Tensor> {
        let op = format!("matmul_swiglu {:?}+{:?} {:?}", g.dtype, u.dtype, g.shape);
        self.time_w(op, weight_bytes(g) + weight_bytes(u), || self.inner.matmul_swiglu(g, u, x))
    }
    fn matmul_add(&self, w: &Tensor, x: &Tensor, r: &Tensor) -> R<Tensor> {
        let op = format!("matmul_add {:?} {:?}", w.dtype, w.shape);
        self.time_w(op, weight_bytes(w), || self.inner.matmul_add(w, x, r))
    }
    fn kv_store(&self, c: &mut Tensor, off: usize, rows: &Tensor) -> R<()> {
        self.time("kv_store", || self.inner.kv_store(c, off, rows))
    }
    fn attention_cached(&self, q: &Tensor, k: &Tensor, v: &Tensor, n: usize) -> R<Tensor> {
        self.time("attention_cached", || self.inner.attention_cached(q, k, v, n))
    }
    fn attention_cached_window(&self, q: &Tensor, k: &Tensor, v: &Tensor, n: usize, w: KeyWindow) -> R<Option<Tensor>> {
        self.time("attention_cached_window", || self.inner.attention_cached_window(q, k, v, n, w))
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: decode_profile <gguf> [n_decode] [n_prompt]");
    let n_decode: usize = args.next().map_or(128, |s| s.parse().expect("n_decode"));
    let n_prompt: usize = args.next().map_or(if n_decode == 0 { 512 } else { 4 }, |s| s.parse().expect("n_prompt"));
    let threads = bfi_core::init_global_pool();

    let timed = Arc::new(Timed { inner: CpuBackend, ops: Mutex::default() });
    let file = bfi_gguf::GgufFile::open(&path)?;
    let model = bfi_models::load_model(&file, timed.clone())?;
    let mut layout = model.state_layout();
    let ctx = std::env::var("PROF_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(n_prompt + n_decode + 8);
    layout.n_ctx = layout.n_ctx.min(ctx);
    let mut state = bfi_models::SeqState::allocate(&layout);

    let prompt: Vec<u32> = [9707u32, 11, 1879, 0].into_iter().cycle().take(n_prompt.max(1)).collect();
    let pos: Vec<i32> = (0..prompt.len() as i32).collect();
    if n_decode == 0 {
        println!("model {path}\nthreads {threads}, simd {:?}, KV {:?}", bfi_core::simd_level(), bfi_models::kv_cache::kv_dtype());
        return profile_prefill(&*model, &timed, &layout, &prompt, &pos);
    }
    let mut logits = model.forward(&prompt, &pos, &mut state)?;
    timed.ops.lock().unwrap().clear();

    let mut forward = Duration::ZERO;
    let mut sampling = Duration::ZERO;
    for _ in 0..n_decode {
        let s0 = Instant::now();
        let next = greedy_like_the_runtime(&logits.values);
        sampling += s0.elapsed();
        let p = [state.n as i32];
        let t0 = Instant::now();
        logits = model.forward(&[next], &p, &mut state)?;
        forward += t0.elapsed();
    }

    let per = |d: Duration| d.as_secs_f64() * 1e3 / n_decode as f64;
    let ops = timed.ops.lock().unwrap();
    println!("model {path}\nthreads {threads}, simd {:?}, {n_decode} decodes after a {}-token prompt, KV {:?}", bfi_core::simd_level(), prompt.len(), bfi_models::kv_cache::kv_dtype());
    println!("forward {:.3} ms/token ({:.2} tok/s), greedy sampler {:.3} ms/token", per(forward), n_decode as f64 / forward.as_secs_f64(), per(sampling));
    print_ops(&ops, forward, n_decode, "token");
    // `4 × threads` tasks is a GEMV's split (`par::TASKS_PER_THREAD` tasks per thread).
    let team = |n_tasks| median_region_us(|| bfi_core::empty_region(1, n_tasks));
    let (one_each, gemv_split) = (team(threads), team(4 * threads));
    println!("empty team region (every decode region) over {threads} tasks: {one_each:.2} us, over {} tasks: {gemv_split:.2} us", 4 * threads);
    let prefill = median_region_us(|| bfi_core::empty_region(usize::MAX, threads));
    println!("empty rayon fork-join (prefill regions only) over {threads} tasks: {prefill:.2} us");
    Ok(())
}

/// Timed prefills of a prefill profile.
const PREFILL_REPS: usize = 3;

/// The prefill table: `prompt` in one forward from an empty state, per op.
fn profile_prefill(model: &dyn bfi_models::Model, timed: &Timed, layout: &bfi_models::StateLayout, prompt: &[u32], pos: &[i32]) -> anyhow::Result<()> {
    let mut forward = Duration::ZERO;
    // Throwaway switch: one state for every repetition, as llama-bench keeps its context.
    let reuse = std::env::var_os("PROF_REUSE").is_some();
    let mut kept = bfi_models::SeqState::allocate(layout);
    for rep in 0..=PREFILL_REPS {
        let mut fresh = (!reuse).then(|| bfi_models::SeqState::allocate(layout));
        let state = fresh.as_mut().unwrap_or(&mut kept);
        assert!(state.rewind(0));
        let t0 = Instant::now();
        std::hint::black_box(model.forward(prompt, pos, state)?);
        let dt = t0.elapsed();
        if rep == 0 {
            timed.ops.lock().unwrap().clear();
        } else {
            forward += dt;
        }
        if rep == PREFILL_REPS {
            let of = |f: &str, k: &str| std::fs::read_to_string(f).unwrap_or_default().lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1).map(str::to_string)).unwrap_or_default();
            println!("MEM {} {}", of("/proc/self/status", "VmHWM"), of("/proc/self/smaps_rollup", "AnonHugePages"));
        }
    }
    let secs = forward.as_secs_f64() / PREFILL_REPS as f64;
    println!("prefill of {} tokens: {:.1} ms ({:.2} tok/s), mean of {PREFILL_REPS}", prompt.len(), secs * 1e3, prompt.len() as f64 / secs);
    print_ops(&timed.ops.lock().unwrap(), forward, PREFILL_REPS, "prefill");
    Ok(())
}

/// The per-op table over `n` forwards of `forward` total wall time, largest first; `per`
/// names one forward ("token", "prefill").
fn print_ops(ops: &BTreeMap<String, (Duration, u64, u64)>, forward: Duration, n: usize, per: &str) {
    let ms = |d: Duration| d.as_secs_f64() * 1e3 / n as f64;
    let share = |d: Duration| 100.0 * d.as_secs_f64() / forward.as_secs_f64();
    println!("| op | calls/{per} | ms/{per} | % of forward | GB/s (weight bytes / op time) |\n|---|---|---|---|---|");
    let mut rows: Vec<_> = ops.iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1 .0));
    for (op, (d, calls, bytes)) in rows {
        let gbs = if *bytes > 0 { format!("{:.1}", *bytes as f64 / d.as_secs_f64() / 1e9) } else { "-".to_string() };
        println!("| {op} | {:.1} | {:.3} | {:.1} | {gbs} |", *calls as f64 / n as f64, ms(*d), share(*d));
    }
    let outside = forward.saturating_sub(ops.values().map(|v| v.0).sum());
    println!("| outside the backend (copies, KV prefix, logits row) | - | {:.3} | {:.1} | - |", ms(outside), share(outside));
}

/// The runtime's greedy pick, cost-alike: two full-vocab copies, the `(id, logit)` pairs,
/// then the argmax (`bfi_runtime::sample` at temperature 0 via `Engine::pick`).
fn greedy_like_the_runtime(logits: &[f32]) -> u32 {
    let masked = logits.to_vec();
    let again = std::hint::black_box(masked.to_vec());
    let vals: Vec<(u32, f32)> = again.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
    let mut best = (0u32, f32::NEG_INFINITY);
    for &(i, v) in &vals {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

/// Median µs of 2000 back-to-back calls of `region` (one empty parallel region each, as a
/// decode step's regions run: back to back, workers still spinning).
fn median_region_us(region: impl Fn()) -> f64 {
    let mut samples: Vec<f64> = (0..2000)
        .map(|_| {
            let t0 = Instant::now();
            region();
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}
