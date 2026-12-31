//! Time per GPU operation at a real model's shapes, once warm:
//! `cargo run --release -p bfi-core --features webgpu --example gpu_ops -- [n_embd n_ff n_head n_kv]`
//!
//! Each line is wall time per launch over enough launches to fill the queue, ended by a drain.
use std::time::Instant;

use bfi_core::resident::{block_on, open_native, Gpu};

fn time(g: &Gpu, name: &str, mut f: impl FnMut()) {
    // The first launches compile the pipeline.
    let t0 = Instant::now();
    f();
    block_on(g.drain()).unwrap();
    let first = t0.elapsed().as_secs_f64() * 1e3;
    for _ in 0..3 {
        f();
    }
    block_on(g.drain()).unwrap();
    let (mut n, t) = (0, Instant::now());
    while t.elapsed().as_secs_f64() < 0.4 {
        for _ in 0..8 {
            f();
        }
        block_on(g.drain()).unwrap();
        n += 8;
    }
    println!(
        "{name:<34} {:>9.3} ms   first {first:>8.1} ms",
        t.elapsed().as_secs_f64() * 1e3 / n as f64
    );
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("a number"))
        .collect();
    let [e, ff, hq, hkv] = a.try_into().unwrap_or([2560, 9728, 32, 8]);
    let d = 128;
    let g = open_native().expect("a GPU");
    let weight = |ty: u32, n_in: usize, n_out: usize| {
        let bytes = bfi_gguf::synthetic_blocks(ty, n_in / 256 * n_out, 7).unwrap();
        g.upload_weight("w", ty, &[n_in as u64, n_out as u64], &bytes)
            .unwrap()
    };
    let (up, wq, down) = {
        let q4 = |n_in, n_out| weight(bfi_gguf::TYPE_Q4_K, n_in, n_out);
        (q4(e, ff), q4(e, hq * d), q4(ff, e))
    };
    // A Q4_K_M file keeps some of its matrices, and the output head, in Q6_K.
    let (down6, head) = (
        weight(bfi_gguf::TYPE_Q6_K, ff, e),
        weight(bfi_gguf::TYPE_Q6_K, e, 151_936),
    );
    for t in [1usize, 8, 32, 64] {
        println!("-- {t} tokens");
        let x = g.upload_f32(&vec![0.01; t * e]);
        let f = g.upload_f32(&vec![0.01; t * ff]);
        time(&g, "matmul up   (n_embd -> n_ff)", || {
            drop(g.matmul(&up, &x, t))
        });
        time(&g, "matmul wq   (n_embd -> heads)", || {
            drop(g.matmul(&wq, &x, t))
        });
        time(&g, "matmul down (n_ff -> n_embd)", || {
            drop(g.matmul(&down, &f, t))
        });
        time(&g, "matmul down, Q6_K", || drop(g.matmul(&down6, &f, t)));
        if t == 1 {
            time(&g, "output head, Q6_K", || drop(g.matmul(&head, &x, t)));
        }
        let norm = g.upload_f32(&vec![1.0; e]);
        time(&g, "rms_norm", || drop(g.rms_norm(&x, &norm, t, e, 1e-6)));
        time(&g, "swiglu", || drop(g.swiglu(&f, &f)));
        let q = g.upload_f32(&vec![0.01; t * hq * d]);
        for past in [0usize, 448] {
            let kv = g.empty_kv(1024 * hkv * d, true);
            g.write_kv(
                &g.upload_f32(&vec![0.01; (past + t) * hkv * d]),
                &kv,
                0,
                (past + t) * hkv * d,
            );
            time(&g, &format!("attention after {past}"), || {
                drop(g.attention(&q, &kv, &kv, t, past, hq, hkv, d))
            });
        }
    }
}
