//! The THREADED artifact's pool (feature `threads`, built by `build-threads.mjs` on the
//! pinned nightly with atomics + shared memory). `initThreads(n)` starts
//! wasm-bindgen-rayon's Web Worker pool; from then on `bfi-core`'s `par` helpers run on
//! rayon, and `support().backends.cpu.threads` reports `n`. `threadCheck` is the shipped
//! self-check: a Q1_0 matmul on the pool, bit-compared with the same matmul on one
//! thread, plus how many pool threads answered a broadcast.
//!
//! Requires a cross-origin-isolated context (`SharedArrayBuffer`); the host's loader
//! picks this artifact only there. In the default artifact this module only reports 1.

#[cfg(feature = "threads")]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(feature = "threads")]
static THREADS: AtomicU32 = AtomicU32::new(0);

/// Threads the CPU kernels run on.
pub fn count() -> u32 {
    #[cfg(feature = "threads")]
    return THREADS.load(Ordering::Relaxed).max(1);
    #[cfg(not(feature = "threads"))]
    1
}

/// `initThreads(n)`: start the pool of `n` workers (once; a second call rejects).
#[cfg(feature = "threads")]
#[wasm_bindgen::prelude::wasm_bindgen(js_name = initThreads)]
pub async fn init_threads(n: u32) -> Result<f64, wasm_bindgen::JsValue> {
    let n = n.max(1);
    wasm_bindgen_futures::JsFuture::from(wasm_bindgen_rayon::init_thread_pool(n as usize)).await?;
    THREADS.store(n, Ordering::Relaxed);
    Ok(n as f64)
}

/// `threadCheck(rows)`: `{ threads, threadsUsed, identical, parallelMs, sequentialMs }`
/// for a `rows × 2048` Q1_0 matmul over 4 tokens.
///
/// `threadsUsed` is the number of distinct pool threads that ran one closure broadcast to
/// the whole pool, so a working pool gives exactly `threads`, whatever the scheduling. It
/// does not say how the matmul's tasks were shared out (that depends on the scheduler). The
/// broadcast waits for every thread: with a worker that never started, this never returns.
#[cfg(feature = "threads")]
#[wasm_bindgen::prelude::wasm_bindgen(js_name = threadCheck)]
pub fn thread_check(rows: u32) -> Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue> {
    use bfi_core::{with_sequential, Backend, CpuBackend, DType};

    // Waiting on the pool blocks; a browser's main thread may not block (Atomics.wait
    // throws there), so this runs only in a worker — where hosts run bfi anyway.
    if crate::js::present(&crate::js::get(&js_sys::global(), "document")) {
        return Err(crate::js::js_error(bfi_engine::error(
            bfi_engine::Kind::InvalidRequest,
            "threadCheck must run in a worker, not on the page's main thread",
        )));
    }

    let (n_out, n_in, n_tokens) = ((rows.max(64) as usize) / 64 * 64, 2048usize, 4usize);
    let mut seed = 0x9E37_79B9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..n_out * n_in).map(|_| next()).collect();
    let mut bytes = vec![0u8; n_out * n_in / 128 * 18];
    for (b, blk) in bytes.chunks_exact_mut(18).enumerate() {
        bfi_gguf::quantize_row_q1_0(&w[b * 128..(b + 1) * 128], blk);
    }
    let xs: Vec<f32> = (0..n_tokens * n_in).map(|_| next()).collect();
    let cpu = CpuBackend;
    let weights = cpu.upload_quant(&[n_out, n_in], DType::Q1_0, &bytes).expect("weights");
    let x = cpu.upload_f32(&[n_tokens, n_in], &xs).expect("activations");

    let now = || js_sys::Date::now();
    let t0 = now();
    let one = with_sequential(|| cpu.matmul_q(&weights, &x).expect("sequential matmul"));
    let t1 = now();
    let many = cpu.matmul_q(&weights, &x).expect("parallel matmul");
    let t2 = now();

    // Runs once on every pool thread. (Spawned tasks do not: one worker can take them all
    // before the others wake.)
    let used: std::collections::BTreeSet<_> =
        rayon::broadcast(|_| rayon::current_thread_index()).into_iter().flatten().collect();
    let identical = one
        .as_f32()
        .unwrap()
        .iter()
        .zip(many.as_f32().unwrap())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    Ok(crate::js::to_js(&serde_json::json!({
        "threads": count(),
        "threadsUsed": used.len(),
        "identical": identical,
        "sequentialMs": t1 - t0,
        "parallelMs": t2 - t1,
        "rows": n_out,
    })))
}
