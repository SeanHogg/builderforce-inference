# CPU prefill, AI-15 Phase 2: integer tiles, row-group repack, parallel attention (2026-12-22)

Every number in this file was measured on the machine below. Nothing is estimated.

## Machine and conditions

- AMD Ryzen 7 7735HS (8 physical / 16 logical cores, AVX2 + FMA + F16C, no AVX-512, no `avx_vnni`), 64 GB RAM, Windows 11 Pro 10.0.26300, rustc 1.95.0, `--release` (thin LTO, codegen-units 1). Default thread count = physical cores = 8.
- **The machine was loaded the whole time** (other sessions: `tsc`, `node`, VS Code, an ik_llama.cpp build). Total CPU was sampled with `Get-Counter '\Processor(_Total)\% Processor Time'` before every round and is printed next to each round below (38–89 %). Absolute numbers are pessimistic and single runs vary by up to 3×. Every comparison is therefore **interleaved round-robin**: inside a round, each variant runs back to back on the same shape/model, so background load hits them alike. Medians are the headline; min/max are given so the spread is visible.
- NEON was compiled and clippy-checked for `aarch64-unknown-linux-gnu` (both the `vmull` table and the `dotprod`/`sdot` table, `cargo build --release` included, so the `sdot` inline asm assembles), but **not executed**: there is no ARM hardware here. Its tests run on any aarch64 CI runner.

## Binaries

| name | what it is |
|---|---|
| `p1` | HEAD c3dca71: Phase 1 (f32 activations, one row kernel per (row, token), serial attention) |
| `p2` | this change |
| `p2@BFI_TILE_TOKENS=1` | this change with token tiles capped at 1 (isolates the multi-token tile; the `Q8_0`/`Q1_0` row-group path is unaffected by this knob) |

Intermediate builds were measured while developing and decided the design (raw files kept in the session scratchpad, summarized in "How each step was decided").

## What changed

1. **Activations are quantized once per matmul** (`simd/act.rs`): `Q8_K` (256 values, f32 scale, 16 block sums) for `Q4_K`/`Q6_K`, `Q8_0` (32 values) for `Q8_0`/`Q1_0`. Symmetric ±127 with ggml's round-to-nearest-even, so a token's quantized row is the same alone or in a batch.
2. **Integer tile kernels** (`simd/x86/{q8,kquant}.rs`, `simd/neon/{q8,kquant,idot}.rs`): one weight row's blocks are unpacked once and dotted against up to `max_tokens` tokens (`tile_dispatch!` monomorphizes T = 1..=8). AVX2 uses T = 8 for all four formats (measured below). The NEON tables use T = 8 for `Q8_0`/`Q1_0` and T = 4 for `Q4_K`/`Q6_K` (fewer registers per token there); **no NEON width was measured**, because there is no ARM hardware here. AVX2 uses `sign` + `maddubs` + `madd`; `Q4_K` mins fold through the `Q8_K` block sums, `Q6_K`'s −32 bias through `32·Σ scale·bsum`. NEON uses `vmull`+pairwise adds, or `sdot` when `dotprod` is detected at run time (two kernel tables, picked once). Dispatch is a table (`Kernels::tiles`), not branches. Decode runs the same kernels at T = 1.
3. **Run-time row-group repack** for `Q8_0` and `Q1_0` prefill (`simd/repack.rs`, after ik_llama.cpp's `q8_0_r8`): a prefill task of 16 rows copies each 8-row group into task-local scratch, interleaved 4 bytes per row (`Q1_0` expanded to ±1 bytes), so one 4-byte activation broadcast feeds 8 rows at once. Leftover rows (n_out not a multiple of 8) use the tiles.
4. **Attention runs in parallel over (token, head)** (`cpu/attention.rs`). It was single-threaded; once the matmuls got 4× faster it was the largest e2e prefill cost.
5. Small: `unpack_scale_min_k4` (all 8 K-quant scales/mins in one go, ggml's mask trick) in `bfi-gguf`; the token-major transpose after a prefill matmul is parallel.

Numerics: each (row, token) output is computed by the same float operations at any tile width and in the group kernel (`Q8_0`/`Q1_0`: one `fma(d_w·d_y, exact i32 sum, acc)` per 32-block; K-quants: the same per-token op sequence at every T), so **prefill of n tokens equals n single-token decodes bit for bit** (regression test `regression_tiled_prefill_equals_single_token_decodes_bit_for_bit`) and results stay bit-identical at any thread count. `BFI_SIMD=scalar` keeps the f32 scalar reference path, unchanged.

## Kernel A/B (synthetic 4096×4096 weights, `Backend::matmul_q`)

```
bfi bench-kernel --dtype <dt> --n-out 4096 --n-in 4096 --iters 50 --tokens 1    # decode
bfi bench-kernel --dtype <dt> --n-out 4096 --n-in 4096 --iters 4  --tokens 64   # prefill 64
```
5 rounds, round-robin p1 → p2 → p2@T1. µs per matmul, min / **median** / max.

| dtype | load per round (%) | p1 prefill64 | p2 prefill64 | p2@T1 prefill64 | p1→p2 (median) |
|---|---|---|---|---|---|
| q1_0 | 71.9 45.1 52.6 38.8 52.6 | 53733 / **62160** / 69247 | 14242 / **15294** / 18503 | 14197 / 16237 / 32724 | **4.06×** |
| q8_0 | 41.6 85.0 53.1 59.2 53.8 | 50432 / **52393** / 56528 | 13224 / **13644** / 17803 | 14248 / 14613 / 15947 | **3.84×** |
| q4_k | 47.3 38.8 88.7 79.8 83.5 | 76337 / **79764** / 85162 | 10626 / **14719** / 16523 | 20781 / 24404 / 41412 | **5.42×** |
| q6_k | 77.5 76.5 59.1 68.1 44.8 | 75150 / **79756** / 80591 | 12806 / **14005** / 16723 | 33564 / 34737 / 37846 | **5.69×** |

| dtype | p1 decode | p2 decode | p2@T1 decode | p1→p2 (median) |
|---|---|---|---|---|
| q1_0 | 846 / **1071** / 4719 | 748 / **754** / 1760 | 714 / 838 / 1286 | 1.42× |
| q8_0 | 972 / **1251** / 1854 | 986 / **1182** / 2332 | 1045 / 1469 / 2558 | 1.06× (noise level) |
| q4_k | 1234 / **1544** / 3219 | 458 / **506** / 1140 | 468 / 840 / 1149 | **3.05×** |
| q6_k | 1411 / **1609** / 5289 | 805 / **906** / 1404 | 724 / 1117 / 1832 | 1.78× |

Reading it:
- **Prefill** improves 3.8–5.7× on every tiled format. For the K-quants the multi-token tile alone is worth 1.7× (`q4_k` 24404 → 14719) and 2.5× (`q6_k` 34737 → 14005) over T = 1; the rest is the integer dot itself.
- For `q8_0`/`q1_0` the T = 1 column is close to p2 because full 8-row groups always take the repacked group kernel; only the leftover rows use tiles.
- **Decode**: p2 and p2@T1 run identical decode code (T = 1 in both), so their difference is the noise floor of this run: medians differ by 1.11× (q1_0), 1.24× (q8_0), 1.23× (q6_k) and 1.66× (q4_k). Only the **q4_k** decode gain (3.05×) clears that floor. The q6_k (1.78×) and q1_0 (1.42×) gains are inside it, and q8_0 (1.06×) shows no change; none of these three is a measured decode improvement.

## End to end (`bfi bench <gguf> --pp 512 --tg 128`, 8 threads)

3 rounds, round-robin per model (p1 then p2). tok/s.

| model | round loads (%) | p1 pp512 | p2 pp512 | p1→p2 pp (median) | p1 tg128 | p2 tg128 | p1→p2 tg (median) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 65.7 66.0 47.7 | 16.21 18.21 17.75 → **17.75** | 66.91 74.04 70.92 → **70.92** | **4.00×** | 7.86 11.14 10.16 → **10.16** | 8.54 11.98 10.92 → **10.92** | 1.07× |
| Qwen3-0.6B Q8_0 | 77.4 51.2 45.4 | 17.85 20.76 19.81 → **19.81** | 55.87 57.80 79.28 → **57.80** | **2.92×** | 7.10 8.12 10.87 → **8.12** | 8.25 7.60 10.35 → **8.25** | 1.02× |
| Bonsai-1.7B Q1_0 | 47.5 73.1 42.2 | 8.51 8.24 9.55 → **8.51** | 30.27 36.23 42.44 → **36.23** | **4.26×** | 6.27 6.12 8.26 → **6.27** | 8.81 7.70 9.30 → **8.81** | 1.41× |

Every round has p2 ahead on pp512 for every model (lowest per-round ratio 2.78×). tg128 moves little on the 0.6B models: decode at this size is dominated by non-matmul per-token work and memory, and `bfi bench`'s tg figure carries the caveat already recorded in `vs-llama-cpp-2026-12-22.md` (it divides by 128 even if generation stops early).

## bfi p2 vs llama.cpp b13628 vs ik_llama.cpp (8 threads, same rounds)

3 rounds. In each round, per model: `bfi-p2 bench --pp 512 --tg 128` (BFI_THREADS=8), then `llama-bench -p 512 -n 128 -t 8 -r 1` for llama.cpp b13628 and for ik_llama.cpp (4b410dc, built locally). tok/s, the three rounds then **median**. Round loads (%): Q4_K_M 34.7 / 62.9 / 41.2, Q8_0 34.4 / 61.9 / 34.7, Bonsai 38.0 / 37.4 / 33.8 (scratch script `e2e-vs.sh`).

| model | engine | pp512 | tg128 |
|---|---|---|---|
| Qwen3-0.6B Q4_K_M | bfi p2 | 73.03 73.36 71.03 → **73.03** | 13.23 13.10 14.05 → **13.23** |
| | llama.cpp | 185.36 144.51 185.72 → **185.36** | 17.00 22.68 23.11 → **22.68** |
| | ik_llama.cpp | 143.62 168.51 165.80 → **165.80** | 23.43 23.00 21.52 → **23.00** |
| Qwen3-0.6B Q8_0 | bfi p2 | 72.11 70.92 70.02 → **70.92** | 10.85 10.52 10.89 → **10.85** |
| | llama.cpp | 106.76 108.85 105.20 → **106.76** | 14.19 14.83 15.37 → **14.83** |
| | ik_llama.cpp | 159.68 154.45 154.25 → **154.45** | 15.06 16.47 15.94 → **15.94** |
| Bonsai-1.7B Q1_0 | bfi p2 | 41.04 39.06 35.80 → **39.06** | 9.32 7.69 8.09 → **8.09** |
| | llama.cpp | 39.15 38.60 38.21 → **38.60** | 22.29 21.73 20.77 → **21.73** |
| | ik_llama.cpp | 51.12 50.13 50.13 → **50.13** | 21.86 22.20 22.63 → **22.20** |

bfi p2 as a fraction of each (medians):

| model | pp512 ÷ llama.cpp | pp512 ÷ ik | tg128 ÷ llama.cpp | tg128 ÷ ik |
|---|---|---|---|---|
| Q4_K_M | 0.39 | 0.44 | 0.58 | 0.58 |
| Q8_0 | 0.66 | 0.46 | 0.73 | 0.68 |
| Bonsai Q1_0 | 1.01 | 0.78 | 0.37 | 0.36 |

- Before this change bfi's pp512 was about 0.10–0.25× of llama.cpp (`vs-llama-cpp-2026-12-22.md`, a different and noisier session). After it, bfi matches llama.cpp on the 1-bit model's prefill and reaches 0.39–0.66× on the 0.6B models. **bfi is still behind ik_llama.cpp on every model and metric**, and behind llama.cpp everywhere except Bonsai prefill (a tie). No "faster than ik" claim is supported.
- Which gap is larger now differs per model. Bonsai Q1_0: prefill is at parity with llama.cpp (1.01×) and decode is far behind (0.37×), so decode is its gap. Q4_K_M: prefill (0.39× of llama.cpp, 0.44× of ik) is still a bigger gap than decode (0.58×). Q8_0: prefill vs ik (0.46×) is bigger than decode vs ik (0.68×), and against llama.cpp the two are close (0.66× vs 0.73×).
- Methodology differs between engines: bfi's pp is `512 / elapsed` for a prompt of "The " repeated 512 times with `max_tokens = 1` (includes tokenization and one decoded token); llama-bench pp512 is exactly 512 tokens with no sampling. **Checked:** bfi's tokenizer turns that prompt into **513** tokens for all three models (`Engine::tokenizer().encode(prompt, true)`), so bfi does 513 prefill tokens plus one decode step and reports 512 per elapsed time. Both make bfi's pp figure slightly *pessimistic* (about 0.2 % from the extra token; the decode step is about 1 % at these rates), so the Bonsai "tie" is not inflated by a shorter prompt. The bfi tg caveat above also applies.

## Greedy parity

Quantizing activations to 8 bits changes the numbers every matmul sees (llama.cpp does the same), so greedy outputs are not expected to be bit-identical to Phase 1's f32-activation path. Measured with the golden corpus (`crates/bfi-runtime/tests/golden_greedy.rs`, 20 prompts × 48 generated tokens, Qwen3-0.6B Q4_K_M, ids dumped per prompt):

| comparison | identical prompts (of 20) |
|---|---|
| p2 `BFI_SIMD=scalar` vs Phase 1 scalar | **20** (the scalar reference path is unchanged) |
| p2 `BFI_SIMD=scalar` vs Phase 1 SIMD | 20 |
| p2 SIMD vs Phase 1 SIMD | **9** (11 diverge; first divergence at generated token 0, 1, 2, 3, 3, 5, 16, 21, 29, 33, 43) |
| Phase 1 SIMD vs llama.cpp b13628 (`llama-server`, `temperature 0`, `top_k 1`, 48 tokens) | 9 |
| p2 SIMD vs llama.cpp b13628 | 8 |

So against an independent reference, Phase 2 agrees about as often as Phase 1 did (8 vs 9 of 20; mean length of the common prefix with llama.cpp 23.8 vs 27.4 tokens): neither f32 nor 8-bit activations reproduce llama.cpp's greedy stream, and the divergences are near-ties (for example on prompt 11 the top two logits differ by 0.07 in p2 and 0.20 in the scalar path). The llama.cpp reference ids are committed (`crates/bfi-runtime/tests/fixtures/golden_greedy_llama/`, with the capture script and the GGUF's SHA-256), and `golden_greedy_twenty_prompts_vs_llama` now compares against them and prints the identical-prompt count and mean common prefix, so the two "vs llama.cpp" rows above are reproducible from the repository (`BFI_GOLDEN_GGUF=<Qwen3-0.6B-Q4_K_M.gguf> cargo test --release -p bfi-runtime --test golden_greedy -- --ignored --nocapture`, add `BFI_SIMD=scalar` for the scalar path; `BFI_DUMP_IDS=<dir>` writes the ids to compare two builds). It asserts a regression floor, not parity: ≥ 8/20 identical and a mean common prefix ≥ 20 tokens. It fails when a GGUF is given but a reference is missing. Run after the review fixes, it printed exactly the numbers above: SIMD (AVX2) 8/20 identical, mean common prefix 23.75; `BFI_SIMD=scalar` 9/20, 27.35. Per-kernel correctness is pinned by unit tests: every tile and group kernel equals the registry `vec_dot` of the weight block against the effective (quantized-then-dequantized) activations within 1e-5 of the magnitude, and stays within the 8-bit quantization bound of the f32 dot.

## How each step was decided (intermediate builds, same method)

- **Integer tiles, T = 4 first (p2a)**: prefill64 medians p1 → p2a: q1_0 63752 → 27168 µs, q8_0 97621 → 47113, q4_k 89475 → 27572, q6_k 80207 → 27035 (loads 70–100 %). Kept.
- **Tile width**: prefill64 min/median, T = 1 / 4 / 8: q4_k 50623/80550, 26427/34038, 19524/37079; q6_k 32855/37587, 17843/28018, 15639/18783; q8_0 69288/77286, 28495/38926, 30037/30727; q1_0 29904/33010, 24320/46080, 25191/27570 (loads 56–100 %). T = 8 had the best or tied median for q6_k, q8_0 and q1_0, and the best min for q4_k and q6_k; for q4_k the **median** was better at T = 4 (34038 vs 37079), so q4_k's choice of 8 rests on the min (19524 vs 26427) and on the later 5-round run above (T = 8 median 14719 µs). One width per table was kept for simplicity; `BFI_TILE_TOKENS` stays as the A/B knob.
- **Parallel attention (p2b)**: e2e pp512, p2a → p2b, two rounds: Q4_K_M 23.68/36.44 → 49.30/56.87; Q8_0 35.18/36.06 → 47.92/55.97; Bonsai 20.29/17.74 → 27.78/23.24. Kept.
- **Row-group repack for Q8_0/Q1_0 (p2c)**: a hot-L1 microbenchmark put the 1-row × 8-token tile at 6.9–9.5 GMAC/s and the 8-row group kernel at 13.4–15.5. On the kernel bench (medians p1 / p2b / p2c): q1_0 prefill64 60737 / 24549 / 15877 µs (loads 54–68 %); q8_0 140003 / 28618 / 17812 (loads 83–100 %). Kept.

## Kept, dropped, not done

- Kept: integer tiles (Q4_K, Q6_K, Q8_0, Q1_0; T = 8 on AVX2, measured; on both NEON tables T = 8 for Q8_0/Q1_0 and T = 4 for Q4_K/Q6_K, unmeasured), 8-bit activations on decode and prefill, the Q8_0/Q1_0 row-group repack, parallel attention, parallel transpose.
- **Load-time repack: not done as such.** The repack runs per prefill task into task-local scratch, so the weights in memory stay in GGUF layout (mmap-able, shared with the GPU and decode paths, no second copy) and decode is untouched. The repack cost is inside the p2 numbers above. A load-time copy would only remove that copy cost; it was not built, so there is no measurement for it.
- **Row-group repack for Q4_K/Q6_K: not done.** Their per-block scales are already amortized over 256 values and the tile already reuses each unpacked block for 8 tokens; the analysis found little left to gain, and nothing was measured.
- **f32-activation tile kernels: dropped.** With activations quantized on every path they would be dead code; the old f32-activation row kernels for these four formats were deleted too (`Q5_K`, PQ2, PTQ1 and the rest keep the f32 row path).
- Tests changed on purpose: `regression_quant_matmul_matches_the_dequantized_f32_matmul` (bfi-core) and `fused_q1_matches_cpu_backend` / `gpu_q1_matches_cpu_when_device_present` (gpu) now feed their f32 reference the *effective* activations (quantized and dequantized the same way the CPU does), tolerances unchanged (1e-4 relative for the matmul test, 1e-3 for the two GPU tests). Against raw f32 activations the 8-bit error (for example 12.357 vs 12.400, relative error 0.0072 on the fused Q1_0 GEMV) exceeds those bounds by design. Since the review fixes, both Q1_0 GPU tests ALSO compare the CPU result against raw-f32-activation results (what the GPU computes in production) and bound the difference by the 8-bit error bound `Σ|w_i|·d_i/2` per row, so the real CPU/GPU divergence is pinned rather than hidden.

## Review follow-up (same day)

- **Group repack threshold.** The `Q8_0`/`Q1_0` row-group repack ran at any prefill of 2+ tokens. Measured on AVX2, 4096², `bench-kernel --tokens N`, repack on vs off interleaved, medians. Unmarked cells are from a 7-run pass (loads 9–51 %), cells marked "(5 runs)" from an earlier 5-run pass (loads 9–37 % except where noted). That pass's q8_0 2-token cell ran at 85–99 % load and is discarded.

  | tokens | q8_0 group / tiles (µs) | q1_0 group / tiles (µs) |
  |---|---|---|
  | 2 | 1446 / 1324 | 1880 / 1084 (5 runs, two at 97–98 % load) |
  | 3 | 1382 / 1498 (5 runs) | 2175 / 1708 |
  | 4 | 1488 / 1719 (5 runs) | 2317 / 2269 |
  | 5 | — | 2655 / 2785 |
  | 6 | — | 2598 / 2966 |
  | 8 | 2280 / 3003 (5 runs) | 2387 / 3429 (5 runs) |

  The group kernel now needs at least 3 tokens for `Q8_0` and 5 for `Q1_0` (`GroupDot::min_tokens`, `simd/repack.rs`); shorter prefills use the tiles. Results are unchanged bit for bit either way (same per-(row, token) operations).
- **No per-matmul allocations.** The quantized activations, the prefill column buffer, each task's repack scratch and attention's per-row scores now live in per-thread reusable buffers (`crate::scratch`; buffers over 16 MiB are not kept between calls). Checked against the pre-fix build (p2) on a quiet machine (loads 9–22 %), kernel prefill64 / decode medians in µs, p2 → fixed. First pass, 3 rounds, p2 first in each round: q1_0 13199 → 11820 / 654 → 606; q8_0 13584 → 12820 / 929 → 1026; q4_k 8739 → 9602 / 378 → 421; q6_k 9267 → 12258 / 504 → 618. The K-quant slowdowns did not survive a second pass with the order reversed (fixed build first, 5 rounds): q4_k 8758 → 8529 / 401 → 373; q6_k 10143 → 9557 / 562 → 561. So they came from run order, not from the change. End to end (2 rounds, pp512 tok/s p2 → fixed): Q4_K_M 87.30 / 107.25 → 103.45 / 113.75; Q8_0 93.76 / 104.52 → 106.65 / 103.48; Bonsai 52.47 / 52.63 → 54.93 / 52.88. tg128 was within ±3 %. That is no regression; it is not claimed as a gain either.
- **NEON now runs in CI**: `.github/workflows/cpu-kernels.yml` runs `cargo test -p bfi-core -p bfi-gguf` on `ubuntu-24.04-arm` on every push to main that touches the crates. Its first run (51215639362, commit a65540a) was green on a runner with `asimddp` (dotprod): 65 bfi-core lib tests, including the NEON tile, group and `idot` tests on both kernel tables, plus 2 thread tests and 50 bfi-gguf tests.
