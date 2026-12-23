# CPU kernels, AI-15 Phase 3: 8-row group GEMM for every tiled type, Q5_K / PQ2_0 / PTQ1_0 tiles, exact K-quant epilogue, mlock (2026-12-22/23)

Every number in this file was measured. Nothing is estimated.

## Machine and conditions

- x86: AMD Ryzen 7 7735HS (8 cores / 16 threads, AVX2 + FMA + F16C), Windows 11, rustc 1.95.0, `--release`, 8 threads.
- **The machine was heavily loaded throughout** (other agents building and benchmarking in the same checkout). Total CPU load, sampled before every run, was 30–100 %. Every comparison is therefore interleaved round-robin, and medians are the headline. Single runs vary by up to 3×.
- ARM: the GitHub `ubuntu-24.04-arm` runner. It has `asimddp` (dotprod), so the **sdot** table was measured. The `vmull` fallback table ran its tests but was not timed.

## Binaries

| name | what it is |
|---|---|
| `base` | 63a56f7 (Phase 2 as committed: K-quant 1-row tiles, Q8_0/Q1_0 r8 group, `[row][token]` buffer + transpose) |
| `a1` | this work's first x86 build (groups for all types, f32 epilogue); kernel A/B only |
| `c3` | f0a9346 (this work, final), which also contains the DECODE agent's 72453f2 work (gemv team, KV, rope, elementwise) |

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
4. **Thread split for small n_out:** about 4 tasks per thread, at most 64 rows per task, in whole groups (`task_rows`). Token blocks keep about 128 KB of activations hot beside a task's repack (`token_block`).
5. **Exact K-quant epilogue** (`simd/tile.rs` `k_fold` / `k_fold_merged`). Per block, the kernel forms the exact integers `S = Σ a·Σu·y` and `M = Σ b·bsum` and folds them into an **f64** accumulator per (row, token), rounded to f32 once at the end. Q6_K's −32 offset shares `d`, so it is added as an integer (`b = −32·sc`, `S + M`).
6. **mlock** (`bfi_gguf::mlock`): opt-in via `BFI_MLOCK=1` or `bfi_gguf::set_mlock(true)`; best effort.
   - What gets locked is the resident weight copy (`CpuBackend::upload_quant`); the GGUF map is dropped after load.
   - Windows grows the working-set minimum, then calls `VirtualLock`; unix calls `mlock`.
   - A refusal is printed once on stderr and counted in `mlock_report()`. It never fails the load.
7. **ARM tile-width data in CI** (`.github/workflows/cpu-kernels.yml`): `bfi bench-kernel` on synthetic weights with `BFI_TILE_TOKENS` = 1/2/4/8, five interleaved rounds, printing medians.

Numerics stay bit-exact across batching. The group kernel and the 1-row tile perform the same IEEE operations per (row, token), so prefill of n tokens equals n single-token decodes bit for bit, at any thread count and any width cap. This is covered by `regression_grouped_prefill_equals_single_token_decodes_bit_for_bit` (7 types, n_out = 77, up to 240 tokens) and `check_group` (every width 1..=8, padded stride).

## Kernel A/B (bench-kernel 3072×1024, 512-token prefill, 8 threads, µs, 3 interleaved rounds: min / median / max)

| type | base | a1 |
|---|---|---|
| q4_k | 19583 / 19953 / 23910 | 13457 / 14205 / 20276 |
| q6_k | 21636 / 22030 / 27433 | 14923 / 17985 / 22592 |
| q8_0 | 21731 / 23011 / 24125 | 21860 / 24869 / 27408 (no change: Q8_0 already had the r8 group in base) |
| q5_k | 661351 / 825887 / 869560 | 15148 / 15870 / 19296 (**~50×**: base had no Q5_K kernel) |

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
- **Load-time repack: not done.** The repack runs once per task (0.9–1.3 ns/weight, a few % of a group's compute at 512 tokens). Keeping a second, load-time copy would double the weight memory, or would replace the row layout that decode (gemv) reads. That is not worth it against a few-% cost.
- **Group thresholds** (`min_tokens`): Q8_0 3 (measured in Phase 2). K and low-bit types use 4 and 5; these were not separately A/B'd, and below them the tiles run.
- **Epilogue: f32 → f64** (forced by the golden floor, see below).

## Golden greedy floor (`crates/bfi-runtime/tests/golden_greedy.rs`, Qwen3-0.6B Q4_K_M vs llama.cpp, floor ≥ 8/20 and mean ≥ 20)

| build | identical | mean common prefix |
|---|---|---|
| HEAD 6731586 (no changes from this workstream) | 8/20 | 23.75 |
| f32 epilogue: two FMAs per block, Q6_K's −32 as a second FMA | 6/20 | 19.15 ✗ |
| f32 epilogue with Q6_K's −32 folded in integers | 7/20 | 22.20 ✗ |
| **f64 epilogue (final, f0a9346)** | **8/20** | **25.45** ✓ |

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

## Open

- Q8_0 prefill: the group kernel was already in base, so Q8_0's kernel time did not change; ik is about 1.8× ahead e2e.
- The NEON `vmull` table (no dotprod) is untested for speed; its widths follow the sdot data.
- wasm32 `+simd128` clippy fails on `par.rs: MIN_PAR_ELEMS is never used` (the DECODE agent's file, from 72453f2), not on these kernels.
