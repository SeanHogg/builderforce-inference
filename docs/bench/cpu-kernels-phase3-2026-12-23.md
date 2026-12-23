# CPU kernels, AI-15 Phase 3: 8-row group GEMM for every tiled type, Q5_K / PQ2_0 / PTQ1_0 tiles, exact K-quant epilogue, mlock (2026-12-22/23)

Every number in this file was measured. Where a figure is derived from measurements (the repack share below), the derivation is stated next to it.

## Machine and conditions

- x86: AMD Ryzen 7 7735HS (8 cores / 16 threads, AVX2 + FMA + F16C), Windows 11, rustc 1.95.0, `--release`, 8 threads.
- **The machine was heavily loaded throughout** (other agents building and benchmarking in the same checkout). Total CPU load, sampled before every run, was 30–100 %. Every comparison is therefore interleaved round-robin, and medians are the headline. Single runs vary by up to 3×.
- ARM: the GitHub `ubuntu-24.04-arm` runner. It has `asimddp` (dotprod), so the **sdot** table was measured. The `vmull` fallback table ran its tests but was not timed.

## Binaries

| name | what it is |
|---|---|
| `base` | 63a56f7 (Phase 2 as committed: K-quant 1-row tiles, Q8_0/Q1_0 r8 group, `[row][token]` buffer + transpose) |
| `a1` | this work's first x86 build (groups for all types, f32 epilogue); kernel A/B only |
| `c3` | f0a9346 (this work, final f64 epilogue), which also contains the DECODE agent's 72453f2 work (gemv team, KV, rope, elementwise) |
| `r2` | ac8f113 (review fixes: measured group thresholds, pack-budget cap, mlock guard) |

## Profile first (base, Qwen3-0.6B Q4_K_M, pp512, 8 threads, load 22.7 %, 71.8 tok/s)

A scratch `Backend` wrapper timed every op. Total op time was 6471 ms over the bench.

| op | ms | share |
|---|---|---|
| rope (serial) | 1483 | 22.9 % |
| attention prefill | 1177 | 18.2 % |
| matmul Q4_K 3072×1024 (ffn gate/up) | 1163 | 18.0 % |
| qmatmul transpose (`[row][token]` → token-major) | 362 | 5.6 % |
| add / rms_norm[128] / swiglu | 212 / 200 / 194 | |
| activation quantize | 130 | |

All matmuls together took about 2.95 s. The base kernel scaled poorly with threads: q4_k 3072×1024×512 took 49–54 ms at 1 thread, 31–37 at 2, 24–27 at 4 and 15 at 8.

After this work (profiled `a1` build), op time was about 4.17 s:

| op | ms |
|---|---|
| attention | 1243 |
| matmul 3072×1024 | 812 |
| 2048×1024 | 302 |
| 1024×2048 | 240 |
| rope | 229 |
| 1024×1024 | 211 |
| Q6_K 1024×3072 | 181 |
| add / swiglu / rms_norm | 175 / 170 / 170 + 112 |

The matmuls now take about 2.0 s, down from 2.95 s. **The largest remaining prefill costs are attention and the element-wise ops (rope, norms, add, swiglu).** They live in the DECODE agent's files (`cpu.rs`, `cpu/attention.rs`, `cpu/rope.rs`) and are outside this workstream.

## What changed (this workstream)

1. **An 8-row × T-token register-tile GEMM for every tiled type** (`simd/x86/group.rs`, `simd/neon/group.rs`), after ik_llama.cpp's `_r8` kernels. Each prefill task repacks its 8-row groups ONCE into scratch (`simd/repack.rs`), then runs every group against each block of tokens.
   - **q8 layout** (288 B per 32 weights × 8 rows: 8 f32 scales + 8 × 32 code bytes). Shared by Q8_0, Q1_0, PQ2_0 and PTQ1_0 through `bfi_gguf::CodesFn` decoders.
   - **k layout** (2880 B per 256 weights × 8 rows: d[8], m[8], i16 scales, i16 offset pairs, 64 × 32 unsigned value bytes). Shared by Q4_K, Q5_K and Q6_K through `bfi_gguf::KBlock` unpackers.
   - Before this, only Q8_0/Q1_0 had a group kernel; the K-quants ran 1-row tiles.
2. **AVX2 + NEON tiles for Q5_K, PQ2_0 (142) and PTQ1_0 (143)**, through `Kernels::tiles`. Q5_K prefill previously ran the f32 dequant path.
3. **Direct token-major writes** (`cpu/qmatmul.rs`, `Columns`). This removes the `[row][token]` buffer and its transpose (5.6 % of prefill).
4. **Thread split for small n_out:** about 4 tasks per thread, at most 64 rows per task, in whole groups (`task_rows`), and at most 256 KiB of repacked group per task (`pack_rows`; at n_in = 8192 a 64-row Q4_K repack would be about 737 KB, past L2). Token blocks keep about 128 KB of activations hot beside a task's repack (`token_block`).
5. **Exact K-quant epilogue** (`simd/tile.rs` `k_fold` / `k_fold_merged`). Per block, the kernel forms the exact integers `S = Σ a·Σu·y` and `M = Σ b·bsum` and folds them into an **f64** accumulator per (row, token), rounded to f32 once at the end. Q6_K's −32 offset shares `d`, so it is added as an integer (`b = −32·sc`, `S + M`).
6. **mlock** (`bfi_gguf::mlock`): opt-in via `BFI_MLOCK=1` or `bfi_gguf::set_mlock(true)`; best effort.
   - What gets locked is the resident weight copy (`CpuBackend::upload_quant`); the GGUF map is dropped after load.
   - Windows grows the working-set minimum, then calls `VirtualLock`; unix calls `mlock`. Only whole pages inside the buffer are locked (rounded inward), so a page shared with another allocation is never locked.
   - The lock is an `MlockGuard` stored with the resident tensor (`Storage::Quant { pin, .. }`). Dropping the tensor runs `VirtualUnlock` / `munlock` and shrinks the working-set minimum back, so reloading models does not leak locked quota. `mlock_report()` counts locked, released and refused bytes.
   - A refusal is printed once on stderr and counted in `mlock_report()`. It never fails the load.
7. **ARM data in CI** (`.github/workflows/cpu-kernels.yml`): `bfi bench-kernel` on synthetic weights, five interleaved rounds, printing medians. It first measured tile widths (`BFI_TILE_TOKENS` = 1/2/4/8), now tile-only vs group+repack (`BFI_GROUP_MIN_TOKENS`) at 4–64 tokens.

Numerics stay bit-exact across batching. The group kernel and the 1-row tile perform the same IEEE operations per (row, token), so prefill of n tokens equals n single-token decodes bit for bit, at any thread count and any width cap. Covered by:
- `regression_grouped_prefill_equals_single_token_decodes_bit_for_bit` (7 types, n_out = 77, up to 240 tokens);
- `regression_prefill_equals_the_decode_tile_at_any_thread_count` (prefill on the pool and under `par::with_sequential`, each token against the decode tile at stride `n_in/ELEMS`);
- `check_group` (every width 1..=8, padded stride);
- the saturation tests (`simd/saturation_tests.rs`): every code at its extreme (Q4_K 15, Q5_K 31, Q6_K 63, Q8_0 −128, all-ones low-bit) with activations all +127, then all −127, against an f64 dequant reference, and group == tile, for the AVX2 table and both NEON tables.

## Kernel A/B (bench-kernel 3072×1024, 512-token prefill, 8 threads, µs, 3 interleaved rounds: min / median / max)

| type | base | a1 |
|---|---|---|
| q4_k | 19583 / 19953 / 23910 | 13457 / 14205 / 20276 |
| q6_k | 21636 / 22030 / 27433 | 14923 / 17985 / 22592 |
| q8_0 | 21731 / 23011 / 24125 | 21860 / 24869 / 27408 (no change: Q8_0 already had the r8 group in base) |
| q5_k | 661351 / 825887 / 869560 | 15148 / 15870 / 19296 (**~50×**: base had no Q5_K kernel) |

Second run with the final f64 epilogue (`c3`) and the review build (`r2`): same shape, 5 interleaved rounds over all four binaries, **load 99–100 %** (so absolute µs are higher than the table above; compare within a row).

| type | base | a1 (f32 epilogue) | c3 (f64 epilogue) | r2 |
|---|---|---|---|---|
| q4_k | 33541 / 46138 / 57416 | 16984 / 25391 / 30714 | 19053 / 24965 / 36536 | 26359 / 27470 / 29069 |
| q6_k | 31720 / 33648 / 66133 | 22625 / 25776 / 31483 | 22423 / 24909 / 40278 | 21864 / 23657 / 41647 |
| q8_0 | 32285 / 36948 / 49862 | 29508 / 32932 / 34160 | 29738 / 30480 / 36304 | 30455 / 31127 / 41904 |
| q5_k | 857843 / 872038 / 904351 | 23273 / 26460 / 55031 | 21890 / 28725 / 32131 | 22533 / 28259 / 34725 |

The f64 epilogue costs nothing measurable at pp512: c3's medians are within the spread of a1's. r2 runs the same kernels at 512 tokens (above every threshold); its medians differ from c3's by up to 10 % (q4_k 27470 vs 24965 µs), within c3's min–max spread (19053–36536) at this load.

Hot-cache single-thread throughput (scratch harness, GMAC/s, noisy under load): the group beats the 1-row tile by 2–5× at every width.
- Q4_K: group 26–37 vs tile 10–17.
- Q6_K: group 22–26 vs tile 10.
- Q8_0: group 11–22 vs tile 3–5.
- Low-bit types: group 12–30 vs tile 2–5.

Repack cost was 0.9–1.1 ns/weight for K and 1.3 for Q8_0. `-C target-cpu=native` gave nothing.

## How the step choices were made

- **AVX2 group width** (`GROUP_TOKENS`; scratch build with max 8, `BFI_TILE_TOKENS` caps, pp512 3072×1024, 5 interleaved rounds, median ms):

  | type | T=4 | T=6 | T=8 | base |
  |---|---|---|---|---|
  | q4_k | 23.9 | 38.6 | 31.7 | 41.0 |
  | q6_k | 33.0 | 26.7 | 35.9 | 40.2 |
  | q8_0 | 38.2 | 33.8 | 41.3 | 53.7 |
  | q5_k | 22.7 | 37.0 | 37.9 | 932 |

  Load was 60–100 %, and no width wins consistently. **Kept 4** (fewest registers, and it matches ARM).
- **NEON widths:** CI run 51248529977, ARM runner, sdot table, synthetic 3072×1024, median of 5 interleaved rounds, µs.

  | type | T=1 | T=2 | T=4 | T=8 |
  |---|---|---|---|---|
  | q4_k pp512 | 14766 | 13746 | **13000** | 13864 |
  | q5_k pp512 | 14776 | 13983 | **13007** | 13969 |
  | q6_k pp512 | 14651 | 13550 | **12847** | 13703 |
  | q8_0 pp512 | 9973 | 9268 | **8699** | 9047 |
  | q1_0 pp512 | 10544 | 9832 | **9487** | 9600 |
  | q4_k 4-token batch | 326 | 307 | 299 | 298 |
  | q8_0 4-token batch | 278 | 289 | 273 | 299 |

  → **NEON `K_TILE_TOKENS = 4`, `GROUP_TOKENS = 4`** (8 is 3–7 % slower at pp512). The 1-row Q8 tile stays at 8: the cap limits tile and group together, so the tile width is not isolated here. This data was taken with the f32 epilogue; the f64 epilogue costs a few ops per block per token.
- **Load-time repack: not done.** The repack runs once per task. Single-thread it measured 0.9–1.3 ns/weight, which for 3072×1024 is 2.8–4.1 ms of CPU time per call, spread over 8 threads. The fixed per-call cost of the group path was measured as the intercept of a least-squares line through the group-forced time at 64/128/256/512 tokens (`r2`, `BFI_GROUP_MIN_TOKENS=1`, 5 interleaved rounds, medians, load 99–100 %):

  | type | 64 | 128 | 256 | 512 tokens (µs) | intercept | intercept / 512-token call |
  |---|---|---|---|---|---|---|
  | q4_k | 7808 | 10115 | 14004 | 25373 | 4912 | 19 % |
  | q6_k | 7237 | 13680 | 17176 | 25487 | 6925 | 27 % |
  | q8_0 | 8192 | 12899 | 22730 | 34214 | 5684 | 17 % |

  The intercept is an upper bound on the repack: it also holds task dispatch and the per-call activation setup, and under 100 % load it is inflated. So the repack is **at most 17–27 %** of a pp512 call here, not "a few %" as the first draft of this file said. A load-time copy would double the weight memory, or would replace the row layout that decode (gemv) reads. It is kept as an open item (below) until the repack share is isolated on a quiet machine.
- **Group thresholds** (`min_tokens`, per type and architecture): tile-only (`BFI_GROUP_MIN_TOKENS=1000000`) vs group+repack (`BFI_GROUP_MIN_TOKENS=1`), 3072×1024, 5 interleaved rounds, median µs, group/tile ratio (< 1 = group wins). The threshold is the first measured batch where the group wins and stays ahead. Before this they were 3 / 5 / 4 and unmeasured; at 4–8 tokens, the spec-decode verify and small chunked-prefill sizes, that cost 1.2–5.4×.

  x86 (AVX2, load 46–80 %):

  | type | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | threshold |
  |---|---|---|---|---|---|---|---|---|---|
  | q8_0 | 1.27 | 1.22 | 1.07 | 0.88 | 1.02 | 0.79 | 0.65 | 0.56 | **16** |
  | q1_0 | 3.46 | 1.99 | 1.63 | 1.26 | 1.14 | 0.94 | 0.79 | 0.64 | **32** |
  | pq2 | 3.00 | 1.88 | 1.19 | 1.39 | 0.83 | 0.91 | 0.82 | 0.73 | **24** |
  | ptq1 | 4.01 | 2.44 | 1.71 | 1.34 | 1.01 | 0.86 | 0.71 | 0.64 | **32** |
  | q4_k | 2.37 | 1.91 | 1.17 | 1.37 | 1.01 | 1.12 | 1.03 | 0.91 | **64** |
  | q5_k | 2.40 | 1.63 | 1.20 | 1.41 | 1.38 | 0.82 | 0.75 | 0.83 | **32** |
  | q6_k | 2.88 | 1.58 | 1.34 | 1.13 | 0.97 | 0.99 | 0.81 | 0.69 | **24** |

  ARM (CI run 51278481926, sdot table, quiet runner):

  | type | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | threshold |
  |---|---|---|---|---|---|---|---|---|---|
  | q8_0 | 1.61 | 1.22 | 0.94 | 0.88 | 0.75 | 0.70 | 0.65 | 0.61 | **12** |
  | q1_0 | 5.03 | 3.40 | 2.31 | 2.00 | 1.50 | 1.24 | 0.98 | 0.87 | **48** |
  | pq2 | 5.10 | 3.37 | 2.28 | 1.98 | 1.48 | 1.26 | 1.01 | 0.89 | **64** |
  | ptq1 | 5.41 | 3.66 | 2.45 | 2.12 | 1.58 | 1.30 | 1.00 | 0.87 | **64** |
  | q4_k | 2.15 | 1.53 | 1.30 | 1.21 | 1.06 | 0.96 | 0.95 | 0.90 | **32** |
  | q5_k | 1.84 | 1.31 | 1.10 | 1.01 | 0.95 | 0.86 | 0.80 | 0.77 | **24** |
  | q6_k | 1.55 | 1.09 | 0.94 | 0.86 | 0.80 | 0.74 | 0.71 | 0.67 | **12** |

  The x86 columns 4/8/16/32 and 12/24/48/64 come from two separate interleaved passes (`thresh.sh`), which is why some neighbours cross (q8_0 16 vs 24). The thresholds live in `GROUP_MIN_TOKENS` in `simd/x86/mod.rs` and `simd/neon/mod.rs`; the vmull NEON table shares the sdot values (not measured separately). `regression_spec_decode_verify_batches_stay_on_the_tiles` keeps every threshold above 8 tokens.
- **Epilogue: f32 → f64** (forced by the golden floor, see below).

## Golden greedy floor (`crates/bfi-runtime/tests/golden_greedy.rs`, Qwen3-0.6B Q4_K_M vs llama.cpp, floor ≥ 8/20 and mean ≥ 20)

| build | identical | mean common prefix |
|---|---|---|
| HEAD 6731586 (no changes from this workstream) | 8/20 | 23.75 |
| f32 epilogue: two FMAs per block, Q6_K's −32 as a second FMA | 6/20 | 19.15 ✗ |
| f32 epilogue with Q6_K's −32 folded in integers | 7/20 | 22.20 ✗ |
| **f64 epilogue (final, f0a9346)** | **8/20** | **25.45** ✓ |
| review fixes (ac8f113: measured thresholds, pack cap, mlock guard) | 8/20 | 25.45 ✓ |

## End to end (bfi bench, pp512 / tg128, 8 threads, 3 interleaved rounds with llama.cpp b13628 and ik_llama.cpp 4b410dc; tok/s, median [min–max]; load 30–100 %)

| model | engine | pp512 | tg128 |
|---|---|---|---|
| Qwen3-0.6B Q4_K_M | bfi base 63a56f7 | 53.7 [34.6–65.0] | 8.6 [6.5–12.0] |
| | **bfi f0a9346** | **86.9 [81.8–89.1]** | 15.0 [13.4–17.0] |
| | llama.cpp | 100.7 [87.5–139.9] | 7.7 [7.6–7.8] |
| | ik_llama.cpp | 90.8 [88.2–97.6] | 8.8 [2.7–9.6] |
| Qwen3-0.6B Q8_0 | bfi base 63a56f7 | 51.7 [18.2–54.5] | 7.4 [0.7–7.5] |
| | **bfi f0a9346** | **65.0 [61.0–79.6]** | 11.2 [9.7–13.5] |
| | llama.cpp | 64.7 [64.1–82.7] | 10.0 [7.2–11.7] |
| | ik_llama.cpp | 120.1 [87.0–156.0] | 11.5 [5.9–17.2] |

- **pp512:** Q4_K_M is 1.62× base; Q8_0 is 1.26× base.
- `f0a9346` also contains the DECODE agent's 72453f2 work (gemv team, KV cache, rope table, elementwise). So the e2e delta, and especially tg128, is not this workstream alone; the kernel A/B above isolates it.
- Q4_K_M now sits at about 86 % of llama.cpp and 96 % of ik on pp512. Q8_0 matches llama.cpp but is about 54 % of ik.
- The remaining prefill gap is mostly outside the matmuls (attention, rope, norms, element-wise; see the profile).
- Absolute numbers sit below the 2026-12-22 baseline (bfi 73 / llama.cpp 185 / ik 166 on Q4_K_M) because load was much higher this time. Only the interleaved ratios are comparable.

## Spec-decode verify cost (Qwen3-4B Q4_K_M, `forward_each` at t tokens)

The workload bench measured a 5-token verify at about 5.7 single-token decode steps. A scratch harness (a copy of `bfi-models/examples/decode_profile.rs` that times `forward_each` at t = 1/2/4/5/8 after a 64-token prompt, rewinding between calls, with the same per-op timer) splits that time. 8 threads, 5 reps per t, per-round medians, binaries interleaved: `head` = de43cce, `h3` = de43cce + 76c9c5e.

| round (load %) | t=2 | t=4 | t=5 | t=8 (× t=1) |
|---|---|---|---|---|
| head (39) | 1.43 | 1.58 | **1.77** | 2.53 |
| head (51) | 1.32 | 1.49 | **1.71** | 2.55 |
| head (100) | 2.82 | 2.06 | 4.70 | 4.48 |
| h3 (62) | 1.25 | 1.39 | **1.76** | 2.57 |
| h3 (63) | 2.43 | 3.08 | 4.63 | 11.17 |
| h3 (61) | 1.25 | 1.53 | **1.89** | 2.62 |

- **At moderate load, a 5-token verify already costs 1.7–1.9× a 1-token forward on both binaries, inside the ≤ 2× target.** It goes to 4.6–4.7× only in rounds at or near 100 % load, where every op is time-sliced. The 5.7× from the workload bench is therefore not the forward pass at quiet load. It is either that bench's load, or cost outside `forward_each`: the verify loop, KV rewind and snapshot, and the per-row logits work over 5 × 151936 floats, all in `bfi-runtime` and not timed here.
- Inside `forward_each` at t=5 (head, median ms per call, versus t=1), matmuls are about 90 % of the timed ops:
  - gate+up `matmul_swiglu` Q4_K 9728×2560: 166 (93 at t=1, 1.8×);
  - the other matmuls: 230 (140, 1.6×);
  - `attention_cached`: 18 (4.5, **4.0×**);
  - rms_norm + rope + outside the backend: 14 (3.9).
- The matmuls already reach the T-wide tile: t ≤ threshold goes `matmul_tiled` → `run_tiles` with T = t (x86 width 8), activations quantized once per call. Each weight block is unpacked once for every token. Per token, a Q4_K block still costs 8 `maddubs`/`madd` plus two horizontal sums and the f64 fold, so the kernel is compute-bound and scales 2.5× from t=1 to t=5. In bench-kernel 9728×2560 at load 26–28 % (7 rounds, median µs): Q4_K 702 → 1790, Q6_K 1211 → 2197 (1.8×).
- **Change (76c9c5e):** tile-only calls now run on the spinning decode team instead of rayon, as the 1-token GEMV already does. Each rayon region parks and wakes its workers, which is costly under contention. bench-kernel 4096×2560, t=5, 8 threads, 7 rounds, median µs:
  - at 99–100 % load: Q4_K 8822 → 4478, Q6_K 16562 → 4318;
  - at load 26–28 % (9728×2560): Q4_K 1868 → 1790, Q6_K 2348 → 2197 (≈ 4–6 %, within the spread).
  - At model level the two binaries are indistinguishable at moderate load (table above). Same kernels, so the results are the same bits.
- A cheaper per-token reduction was tried and dropped: four tokens' horizontal sums at once through `hadd`. It is exact (integer adds), but single-thread bench-kernel was not faster (Q4_K t=5 best-of-5: 5836 µs vs 4482 µs).
- **Outside this workstream:** `attention_cached` scales 4× from t=1 to t=5 (DECODE agent, `cpu/kv.rs` / `cpu/attention.rs`). For t > 1, `matmul_swiglu` composes two matmuls plus a separate swiglu (`cpu.rs`, `compose`). At t=1 the GEMV fuses them into one region.

## Open

- A verify batch's Q4_K tile is compute-bound per token (above). Going further needs the 8-row group kernel at small t without a per-call repack, which means a load-time interleaved layout (more weight memory), or AVX-VNNI on CPUs that have it.
- Q8_0 prefill: the group kernel was already in base, so Q8_0's kernel time did not change; ik is about 1.8× ahead e2e.
- The NEON `vmull` table (no dotprod) is untested for speed; its widths and group thresholds follow the sdot data.
- The repack is at most 17–27 % of a pp512 call (upper bound under 100 % load, above). Isolate it on a quiet machine, then decide on a load-time repack.
