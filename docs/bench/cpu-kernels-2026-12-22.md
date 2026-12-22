# CPU kernels, AI-15 Phase 1: before vs after (2026-12-22)

Every number in this file was measured on the machine below. Nothing is estimated.

## Machine and conditions

- AMD Ryzen 7 7735HS: 8 physical cores, 16 logical (`sysinfo` reports 8 physical). 64 GB RAM (67,408,977,920 bytes). Windows 11 Pro 10.0.26300. rustc 1.95.0, `--release` (thin LTO, codegen-units 1).
- **The machine was heavily loaded the whole time.** Other sessions were running `tsc`, `node` and VS Code, and total CPU sat at about 100% (`Get-Counter`). So single runs vary by 2–3×. To reduce the effect, the A/B pass runs every variant in **round-robin**, so the background load hits each one alike. Each variant ran 3 times, and both the min and the median are reported. Treat the ratios as indicative and the absolute numbers as pessimistic.
- Binaries:
  - `bfi-baseline.exe`: HEAD e51ecc1 kernels plus only the generalized `bench-kernel` (built before any kernel edit).
  - `bfi-after.exe`: this change.
- Variants. Together they separate the contribution of each change:
  | variant | binary | env | what it isolates |
  |---|---|---|---|
  | `base` | baseline | (rayon default = 16 threads) | the starting point |
  | `scalar16` | after | `BFI_SIMD=scalar BFI_THREADS=16` | fused K-quant `vec_dot` and no per-row allocation, no SIMD, same thread count |
  | `after16` | after | `BFI_THREADS=16` | adds the AVX2+FMA kernels |
  | `after8` | after | (default = physical cores = 8) | the shipped default |

## Kernel A/B (synthetic weights, `Backend::matmul_q`)

Commands (scratch script `ab.sh`; each variant 3× round-robin):
```
bfi bench-kernel --dtype <dt> --n-out N --n-in N --iters 50 --tokens 1    # decode
bfi bench-kernel --dtype <dt> --n-out N --n-in N --iters 4  --tokens 64   # prefill 64
```
Values are µs per matmul, shown as min / median of 3. The tok/s projection is `tokens / (336 GEMVs × time)` (48 layers × 7 GEMVs) and uses the **min**.

| dtype | shape | base decode | scalar16 decode | after16 decode | after8 decode | base→after8 decode (min) | proj. tok/s base→after8 |
|---|---|---|---|---|---|---|---|
| q1_0 | 4096² | 16417 / 17870 | 18913 / 20162 | 1639 / 1817 | 1161 / 4114 | **14.1×** | 0.18 → 2.56 |
| q1_0 | 5120² | 24369 / 30573 | 35021 / 39324 | 4647 / 5783 | 2979 / 4508 | **8.2×** | 0.12 → 1.00 |
| q8_0 | 4096² | 8547 / 9387 | 10390 / 11586 | 2857 / 3102 | 1367 / 1575 | **6.3×** | 0.35 → 2.18 |
| q4_k | 4096² | 10754 / 13567 | 8107 / 8441 | 2001 / 3629 | 2253 / 2412 | **4.8×** | 0.28 → 1.32 |
| q6_k | 4096² | 11409 / 12771 | 11263 / 14636 | 2271 / 4757 | 1984 / 3498 | **5.8×** | 0.26 → 1.50 |
| q5_k | 4096² | 9842 / 14427 | 7788 / 9887 | 10052 / 10603 | 9170 / 9302 | 1.07× (fused scalar only, no SIMD kernel) | 0.30 → 0.32 |
| pq2 | 4096² | 15628 / 17755 | 12482 / 22647 | 11207 / 17786 | 14604 / 14878 | 1.07× (scalar, Phase 2) | — |
| pq2 | 5120² | 19962 / 22490 | 20683 / 28826 | 18513 / 25757 | 27068 / 39817 | 0.74× (noise / fewer threads) | — |
| ptq1 | 4096² | 14142 / 17398 | 19230 / 22454 | 15940 / 16357 | 16151 / 21676 | 0.88× (scalar, Phase 2) | — |

| dtype | shape | base prefill64 | scalar16 prefill64 | after16 prefill64 | after8 prefill64 | base→best (min) | proj. tok/s base→after8 |
|---|---|---|---|---|---|---|---|
| q1_0 | 4096² | 266965 / 295394 | 270338 / 291859 | 46265 / 48179 | 61802 / 64678 | 5.8× (after16), 4.3× (after8) | 0.71 → 3.08 |
| q1_0 | 5120² | 471596 / 473841 | 452541 / 466055 | 78068 / 90444 | 118178 / 120570 | 6.0× / 4.0× | 0.40 → 1.61 |
| q8_0 | 4096² | 400687 / 451447 | 411754 / 411849 | 47241 / 50986 | 56898 / 61090 | 8.5× / 7.0× | 0.48 → 3.35 |
| q4_k | 4096² | 432907 / 445390 | 290289 / 294951 | 65343 / 67171 | 79755 / 83692 | 6.6× / 5.4× | 0.44 → 2.39 |
| q6_k | 4096² | 523572 / 531443 | 362415 / 398388 | 64254 / 65448 | 80712 / 81214 | 8.1× / 6.5× | 0.36 → 2.36 |
| q5_k | 4096² | 508112 / 534943 | 356646 / 377368 | 384487 / 399074 | 534924 / 591774 | 1.4× (scalar16) / 0.95× (after8) | — |
| pq2 | 4096² | 581069 / 615935 | 589939 / 665454 | 597923 / 609163 | 885195 / 1023089 | 0.66× at 8 threads | — |
| pq2 | 5120² | 975931 / 1023591 | 969509 / 1024645 | 998657 / 1005760 | 1517339 / 1518626 | 0.64× at 8 threads | — |
| ptq1 | 4096² | 654509 / 659523 | 635467 / 659035 | 620169 / 655135 | 1042774 / 1079341 | 0.63× at 8 threads | — |

How to read the columns:
- **base → scalar16** isolates the fused K-quant `vec_dot` and the removal of the per-row allocation. It helps Q4_K/Q5_K/Q6_K by 1.3–1.5× (prefill and decode medians). For Q1_0/Q8_0 it is neutral to slightly worse, within the noise.
- **scalar16 → after16** is the SIMD gain: 4–10× on Q1_0, Q8_0, Q4_K and Q6_K.
- **after16 → after8** is the thread default.
  - Decode (memory-bound): physical cores is equal or better (Q8_0 2857 → 1367 µs min, Q1_0 1639 → 1161).
  - Prefill (compute-bound): physical cores is **worse** by 20–50% (Q4_K 65 → 80 ms; scalar PQ2/PTQ1 ~600 → ~900–1500 ms).
  - Caveat: under this background load, 16 threads also win a larger share of a contended CPU, so the prefill penalty is probably overstated. It still needs a quiet-machine re-run before the physical-core default is treated as settled.

## Raw `bench-kernel` baseline

`docs/bench/cpu-baseline-2026-12-22.txt` holds the full first baseline: medians of 3 × 30 iterations, `--prefill 64`, taken before any kernel edit. Its numbers sit in the same range as the `base` column above.

## End-to-end, Qwen3-0.6B-Q4_K_M (unsloth, 396,705,472 bytes)

Command: `bfi bench <path>/Qwen3-0.6B-Q4_K_M.gguf --pp 512 --tg 128` (CPU backend), with the 4 variants run round-robin, 2 rounds. The model was pulled into a scratch store (`BFI_MODELS_DIR`), not the user's store.

| variant | pp512 tok/s (rep1, rep2) | tg128 tok/s (rep1, rep2) |
|---|---|---|
| base | 3.80, 4.25 | 1.74, 1.83 |
| scalar16 | 5.10, 5.16 | 2.84, 2.57 |
| after16 | 19.17, 16.24 | 7.77, 4.33 |
| after8 | 17.39, 16.69 | 9.49, 7.74 |

That is **about 4–5× on pp512 and about 4–5× on tg128** from base to after. Caveat: `bfi bench` tg divides 128 by the elapsed time even if generation stops at EOS early. That behaviour predates this change, and the same prompt is used for every variant.

## Correctness: greedy top-1 tokens, baseline vs after

The 20-prompt `golden_greedy` corpus (Qwen3-0.6B-Q4_K_M) was run at 48 generated tokens per prompt. A scratch copy of the test dumps the token ids from each build; the repo test was not changed.

- `after` (AVX2+FMA, 8 threads) vs baseline: **20/20 prompts identical**.
- `after` with `BFI_SIMD=scalar` vs baseline: **20/20 identical**.
- Wall time for the 20 prompts: baseline 700 s, after 146 s, after-scalar 403 s.

**Parity with the old engine is within float tolerance, not bit for bit.** The fused K-quant `vec_dot`s and the SIMD sums reorder the float math. The scalar table is bit-identical to the pre-SIMD formulas, but it now runs the fused K-quant dots, so it is not bit-identical to the old dequant-then-dot either. The evidence is the 20/20 greedy-token match above, plus the unit test `simd_scalar_and_old_engine_agree_on_random_matrices` (`bfi-core/src/simd/tests.rs`). On random Q4_K, Q6_K and Q8_0 matrices (64×1024, 6 activation vectors) it checks the SIMD table, the forced-scalar table and the old dequant→`dot_f32` path. Every output agrees within 1e-5 of the row's Σ|w·x|, and the argmax is the same for every vector.

**wasm32 is unchanged.** On the browser build, Q4_K/Q5_K/Q6_K rows still dequantize the whole row and take one SIMD128 `dot_f32`, which is the pre-port path. The wasm kernel table routes them there, and `regression_wasm_k_quant_rows_keep_the_pre_fused_bits` (`simd/wasm_tests.rs`, `wasm-pack test`) asserts the bits are equal.

## Notes on the harness and the thread default

- `bfi bench-kernel` times `CpuBackend` explicitly. These numbers were taken with a CPU-only build, where backend selection already resolved to the CPU.
- Prefill (`--tokens > 1`) makes one `[n_out × n_tokens]` column buffer per matmul call, the same size as the output, and then transposes it. Next to the row dots this cost is negligible. It is included in the prefill timings above.
- The thread count is resolved in this order: `BFI_THREADS`, then `RAYON_NUM_THREADS`, then physical cores. Physical cores are clamped to the logical count. An explicit request above 4× logical is clamped to 4× logical, with a warning on stderr.

Not run:
- Comparison against llama.cpp's own ids (`BFI_LLAMA_IDS`). No llama.cpp id dumps exist for this corpus. A llama.cpp build is installed (winget `ggml.llamacpp`), but scripting greedy id dumps from it was out of the time box.
- The full 256-token corpus. At baseline speed it takes about 50 minutes, so it was cut to 48 tokens.
