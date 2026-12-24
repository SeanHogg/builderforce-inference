# bfi vs llama.cpp vs ik_llama.cpp, CPU, CI runners, 2026-12-24

Controlled runs on idle GitHub-hosted runners, produced by `.github/workflows/bench-engines.yml` and `bench/engines-bench.mjs`. Two runs on the same day:

- **Run 2 (current definitions)**: https://github.com/SeanHogg/builderforce-inference/actions/runs/51541157510 (both jobs green). bfi A = `cd67a87`, bfi B = `16bfd22`, both carrying the final `bfi bench` pp/tg definitions below. The results, verdicts and reading in this document come from it.
- **Run 1 (old tg definition)**: https://github.com/SeanHogg/builderforce-inference/actions/runs/51521590553. bfi A = `d238ad6`, bfi B = `27bf79d`. Kept as a dated section at the end; its bfi numbers use the old definition and are not comparable with run 2's.

Artifacts `engines-bench-x64` and `engines-bench-arm64` of each run hold `results.json` and `results.md`; the tables below are copied from them.

## What `bfi bench` measures (since `cd67a87`)

- **pp512**: prompt tokens the engine actually read (BOS included) / seconds from the call to the first token chosen.
- **tg128**: generated tokens / seconds from the first token chosen to the last token's forward. Every generated token is forwarded once inside that window; prefill, the prefix-cache insert and the detokenize are outside it. Remaining differences from llama-bench `tg`: the window also holds N-1 greedy picks over the vocab (tokens 2..N), and decoding starts a few prompt tokens deep in the KV cache; llama-bench decodes from an empty cache without sampling.
- A run that stops before 128 tokens prints `tg128: generated N of 128 requested tokens`; the harness then keeps its pp and leaves its tg out. No run in run 2 stopped short.

llama-bench (prebuilt, source, ik) is unchanged: `llama-bench -m <gguf> -p 512 -n 128 -t <n> -r 1`.

## Run 2: runners and harness

| | x64 job | arm64 job |
|---|---|---|
| Runner | `ubuntu-24.04`, image ubuntu24 20261129.29.1 | `ubuntu-24.04-arm`, image ubuntu24-arm64 20261213.212.1 |
| CPU | **AMD EPYC 7763** (Zen 3, no AVX-512), 4 vCPU = 2 physical cores x 2 threads | Neoverse-N2, 4 cores, SVE2, i8mm, bf16, dotprod |
| Threads used | **2** (physical cores, from `lscpu -p=CORE,SOCKET`) | **4** |
| gcc / rustc | 13.3.0 / 1.100.1 | 13.3.0 / 1.100.1 |
| loadavg start / end | 3.62 / 1.75 | 4.09 / 3.72 |
| machine busy % start / end | 0.8 / 0.5 | 0.5 / 0.3 |

- The x64 job got a different CPU from run 1 (EPYC 9V74, Zen 4, AVX-512). x64 numbers and x64 verdicts are therefore not comparable across the two runs. The arm64 job got the same CPU and image in both runs.
- The llama.cpp source and ik_llama.cpp builds were built fresh in this run: the cache keys now carry the CPU model and flags, the image, the gcc version and the cmake flags.
- Other load (machine busy time minus the benchmarked process's own) was sampled before, during (every second) and after each run. The highest reading during any run was 11.2 % (x64) and 6.2 % (arm64), below the 25 % redo limit. All 75 runs per job were first attempts. None was flagged as loaded, none failed, none stopped short. 5 clean samples per cell (a verdict needs at least 3).
- Models pinned by Hugging Face revision (`unsloth/Qwen3-0.6B-GGUF` @ `50968a44`, `prism-ml/Bonsai-1.7B-gguf` @ `210a9e99`). SHA256 checked: `Qwen3-0.6B-Q4_K_M.gguf` `ac2d9771...d524a`, `Qwen3-0.6B-Q8_0.gguf` `e150ed54...1784c`, `Bonsai-1.7B-Q1_0.gguf` `3d7c6c90...f7e3`.
- Builds: llama.cpp tag b13628, prebuilt `llama-b13628-bin-ubuntu-x64.tar.gz` / `ubuntu-arm64.tar.gz`. Source build and ik_llama.cpp `4b410dc16a0a1a2857d2744f7e29f3e4a2145273` use `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=ON`, target `llama-bench`. bfi: `cargo build --release -p bfi`, no RUSTFLAGS.
- 5 rounds. Per round and model, the engine order alternates (odd rounds: bfi_a, llamacpp_prebuilt, bfi_b, llamacpp_source, ik_llama; even rounds reversed).
- Verdict bar: X is "faster" than Y only if min(X) > max(Y), "slower" only if max(X) < min(Y), otherwise "within spread".

## Run 2 results: x64 (EPYC 7763, 2 threads), tok/s, median (min-max)

| Model | Engine | pp512 | pp cv % | tg128 | tg cv % |
|---|---|---|---|---|---|
| Q4_K_M | bfi A | 177.81 (175.21-179.32) | 1.06 | 46.15 (44.89-46.33) | 1.31 |
| Q4_K_M | bfi B | 178.75 (176.73-179.41) | 0.62 | 45.97 (44.41-46.26) | 1.68 |
| Q4_K_M | llama.cpp prebuilt | 177.21 (175.78-178.41) | 0.66 | 58.57 (57.84-59.25) | 0.90 |
| Q4_K_M | llama.cpp source | 176.66 (174.41-177.63) | 0.72 | 57.70 (57.17-58.56) | 0.93 |
| Q4_K_M | ik_llama.cpp | 209.20 (207.69-209.67) | 0.37 | 56.43 (55.12-56.93) | 1.20 |
| Q8_0 | bfi A | 135.95 (135.85-136.42) | 0.17 | 25.20 (25.05-25.26) | 0.32 |
| Q8_0 | bfi B | 136.08 (135.20-136.30) | 0.36 | 25.17 (24.31-25.34) | 1.67 |
| Q8_0 | llama.cpp prebuilt | 139.09 (139.04-139.50) | 0.14 | 42.08 (41.55-42.41) | 0.86 |
| Q8_0 | llama.cpp source | 133.67 (133.31-134.11) | 0.22 | 42.32 (42.04-42.51) | 0.45 |
| Q8_0 | ik_llama.cpp | 184.15 (183.79-184.56) | 0.17 | 45.15 (44.64-45.31) | 0.59 |
| Bonsai Q1_0 | bfi A | 60.31 (60.22-60.53) | 0.21 | 14.91 (14.89-14.93) | 0.11 |
| Bonsai Q1_0 | bfi B | 60.32 (59.94-60.47) | 0.34 | 14.92 (14.88-14.93) | 0.15 |
| Bonsai Q1_0 | llama.cpp prebuilt | 35.30 (35.29-35.32) | 0.04 | 26.05 (25.99-26.09) | 0.16 |
| Bonsai Q1_0 | llama.cpp source | 34.89 (34.83-34.91) | 0.10 | 26.03 (25.97-26.07) | 0.15 |
| Bonsai Q1_0 | ik_llama.cpp | 60.59 (60.04-60.71) | 0.48 | 32.11 (32.01-32.15) | 0.19 |

## Run 2 results: arm64 (Neoverse-N2, 4 threads), tok/s, median (min-max)

| Model | Engine | pp512 | pp cv % | tg128 | tg cv % |
|---|---|---|---|---|---|
| Q4_K_M | bfi A | 169.37 (164.78-172.80) | 1.73 | 63.72 (63.20-65.43) | 1.45 |
| Q4_K_M | bfi B | 170.12 (164.57-172.32) | 1.70 | 63.96 (63.06-64.92) | 1.11 |
| Q4_K_M | llama.cpp prebuilt | 142.51 (140.73-144.34) | 0.94 | 76.57 (74.76-81.83) | 3.63 |
| Q4_K_M | llama.cpp source | 138.86 (136.53-139.58) | 0.84 | 77.83 (76.47-80.58) | 2.38 |
| Q4_K_M | ik_llama.cpp | 293.98 (293.22-296.68) | 0.46 | 61.30 (60.42-62.59) | 1.32 |
| Q8_0 | bfi A | 224.29 (223.63-227.80) | 0.90 | 57.01 (55.88-58.01) | 1.64 |
| Q8_0 | bfi B | 223.75 (220.92-226.04) | 0.91 | 56.47 (55.40-57.90) | 1.60 |
| Q8_0 | llama.cpp prebuilt | 168.06 (167.51-169.67) | 0.63 | 80.61 (79.68-83.65) | 1.97 |
| Q8_0 | llama.cpp source | 158.92 (157.27-160.16) | 0.74 | 78.96 (77.88-83.16) | 2.59 |
| Q8_0 | ik_llama.cpp | 319.43 (312.09-320.51) | 1.07 | 77.12 (70.47-79.41) | 4.42 |
| Bonsai Q1_0 | bfi A | 97.78 (97.30-98.36) | 0.44 | 18.86 (18.79-18.88) | 0.18 |
| Bonsai Q1_0 | bfi B | 97.78 (97.42-98.18) | 0.35 | 18.86 (18.80-18.92) | 0.26 |
| Bonsai Q1_0 | llama.cpp prebuilt | 100.89 (100.59-101.34) | 0.27 | 35.33 (34.99-35.43) | 0.50 |
| Bonsai Q1_0 | llama.cpp source | 91.54 (90.99-91.73) | 0.33 | 34.28 (33.77-34.70) | 1.13 |
| Bonsai Q1_0 | ik_llama.cpp | 78.59 (78.20-78.64) | 0.23 | 31.66 (30.81-31.91) | 1.33 |

## Run 2: A/A noise check (bfi B vs bfi A)

bfi A (`cd67a87`) and bfi B (`16bfd22`) run the same `bfi bench` and engine code; B only adds workflow and harness changes. So B vs A measures noise, not a code change. **All 12 comparisons (3 models x 2 metrics x 2 runners) are "within spread".** B ÷ A medians are 0.998-1.005 for pp512 and 0.991-1.004 for tg128. The cv of a single bfi build is 0.11-1.73 %.

## Run 2 verdicts: bfi A vs the others (bfi B gives the same verdict on every row)

| Runner | Model | vs llama.cpp prebuilt | vs llama.cpp source | vs ik_llama.cpp |
|---|---|---|---|---|
| x64 | Q4_K_M | pp within spread, tg slower | pp within spread, tg slower | pp slower, tg slower |
| x64 | Q8_0 | pp slower, tg slower | pp **faster**, tg slower | pp slower, tg slower |
| x64 | Bonsai Q1_0 | pp **faster**, tg slower | pp **faster**, tg slower | pp within spread, tg slower |
| arm64 | Q4_K_M | pp **faster**, tg slower | pp **faster**, tg slower | pp slower, tg **faster** |
| arm64 | Q8_0 | pp **faster**, tg slower | pp **faster**, tg slower | pp slower, tg slower |
| arm64 | Bonsai Q1_0 | pp slower, tg slower | pp **faster**, tg slower | pp **faster**, tg slower |

Magnitudes (bfi A median ÷ comparator median, in the order prebuilt, source, ik):

- x64 Q4_K_M: pp 1.00, 1.01, 0.85. tg 0.79, 0.80, 0.82.
- x64 Q8_0: pp 0.98, 1.02, 0.74. tg 0.60, 0.60, 0.56.
- x64 Bonsai: pp 1.71, 1.73, 1.00. tg 0.57, 0.57, 0.46.
- arm64 Q4_K_M: pp 1.19, 1.22, 0.58. tg 0.83, 0.82, 1.04.
- arm64 Q8_0: pp 1.33, 1.41, 0.70. tg 0.71, 0.72, 0.74.
- arm64 Bonsai: pp 0.97, 1.07, 1.24. tg 0.53, 0.55, 0.60.

## Verdicts: run 1 (old tg definition) vs run 2

bfi A vs each comparator. **Bold** marks a verdict that changed.

| Runner | Model | Metric | vs prebuilt: run 1 → run 2 | vs source: run 1 → run 2 | vs ik: run 1 → run 2 |
|---|---|---|---|---|---|
| x64 | Q4_K_M | pp512 | slower → **within spread** | slower → **within spread** | slower → slower |
| x64 | Q4_K_M | tg128 | slower → slower | slower → slower | slower → slower |
| x64 | Q8_0 | pp512 | slower → slower | slower → **faster** | slower → slower |
| x64 | Q8_0 | tg128 | slower → slower | slower → slower | slower → slower |
| x64 | Bonsai | pp512 | faster → faster | faster → faster | slower → **within spread** |
| x64 | Bonsai | tg128 | slower → slower | slower → slower | slower → slower |
| arm64 | Q4_K_M | pp512 | faster → faster | faster → faster | slower → slower |
| arm64 | Q4_K_M | tg128 | slower → slower | slower → slower | faster → faster |
| arm64 | Q8_0 | pp512 | faster → faster | faster → faster | slower → slower |
| arm64 | Q8_0 | tg128 | slower → slower | slower → slower | slower → slower |
| arm64 | Bonsai | pp512 | slower → slower | faster → faster | faster → faster |
| arm64 | Bonsai | tg128 | slower → slower | slower → slower | slower → slower |

- **4 verdicts changed, all on x64 and all for pp512.** They do not separate the definition change from the CPU change: run 1's x64 job ran on an EPYC 9V74 with AVX-512, run 2's on an EPYC 7763 without it. On the new CPU, every engine's x64 pp is lower. For example, llama.cpp prebuilt Q4_K_M pp dropped from 280.05 to 177.21 and ik_llama Q8_0 pp from 458.17 to 184.15. bfi A Q4_K_M pp dropped from 214.66 to 177.81.
- **No tg128 verdict changed** on either runner, and **no arm64 verdict changed.**
- On arm64 (same CPU and image in both runs), bfi A moved from `d238ad6` (old definition) to `cd67a87` (new definition): pp512 +2.6 % (Q4_K_M), +2.7 % (Q8_0), +2.9 % (Bonsai); tg128 +0.7 %, +2.8 %, +1.8 %. These moves mix three things: the definition change, the code between the two commits, and run-to-run noise. The comparators also moved between runs without any change (llama.cpp prebuilt Q8_0 tg 76.03 → 80.61, +6.0 %), so the definition's own share cannot be isolated from these two runs.

## Run 2 sanity checks on the harness

- llama.cpp prebuilt vs llama.cpp source: prebuilt is "faster" on pp in 5 of 6 cells (x64 Q4_K_M within spread). On tg it is "within spread" in 5 of 6 cells, "faster" in arm64 Bonsai.
- ik_llama.cpp vs llama.cpp source (same toolchain): ik is "faster" on pp in 5 of 6 cells, "slower" on arm64 Bonsai. On tg it is "faster" on x64 Q8_0 and Bonsai, "slower" on x64 Q4_K_M, arm64 Q4_K_M and arm64 Bonsai, and "within spread" on arm64 Q8_0.

## Reading (run 2)

- **Decode (tg128):** bfi is "slower" than both llama.cpp builds in all 6 cells. The gap is 0.79-0.83x on Q4_K_M, 0.60x (x64) and 0.71-0.72x (arm64) on Q8_0, and 0.53-0.57x on Bonsai. Against ik_llama.cpp, bfi is "slower" in 5 of 6 cells; the exception is arm64 Q4_K_M, where it is "faster" (1.04x, ranges 63.20-65.43 vs 60.42-62.59).
- **Prefill (pp512):**
  - x64 (EPYC 7763): bfi is level with both llama.cpp builds on Q4_K_M, "slower" than prebuilt and "faster" than source on Q8_0 (0.98x / 1.02x), and "faster" on Bonsai (about 1.7x). Against ik_llama.cpp it is "slower" on both Qwen3 quants (0.85x, 0.74x) and level on Bonsai.
  - arm64: bfi is "faster" than both llama.cpp builds on Q4_K_M and Q8_0 (1.19-1.41x). On Bonsai it is "slower" than prebuilt (0.97x) and "faster" than source (1.07x). Against ik_llama.cpp it is "slower" on both Qwen3 quants (0.58x, 0.70x) and "faster" on Bonsai (1.24x).
- **Not measured:** more than 2 physical cores on x64, the Ryzen developer machine, an AVX-512 x64 CPU under the new definitions, or any model other than these three.

## Run 1 (2026-12-24, old tg definition): bfi A `d238ad6` vs bfi B `27bf79d`

Run https://github.com/SeanHogg/builderforce-inference/actions/runs/51521590553.

- **Old definitions.** These builds report tg128 as `128 / (prefill of "Hi" + decode + detokenize)`, whatever the number of tokens generated, and pp512 as `512 / (whole call)`. The bfi numbers below are therefore not comparable with run 2's.
- **Runners.** x64: `ubuntu-24.04`, image 20261129.29.1, **AMD EPYC 9V74** (AVX-512), 2 threads. arm64: `ubuntu-24.04-arm`, image 20261213.212.1, Neoverse-N2, 4 threads. gcc 13.3.0, stable Rust (unpinned at the time).
- **Load.** Machine busy was at most 1 % (x64) and 5.5 % (arm64) before any run; load was checked only before and after each run. All 75 runs per job were first attempts, none failed, 5 samples per cell.
- **Consolidation A/B.** B is the kernel/helper consolidation (`250bcd6`) plus the bench files. **bfi B vs bfi A was "within spread" on all 3 models, both metrics, both runners (12 of 12).** B ÷ A medians were 0.99-1.01 for pp512 and 0.99-1.04 for tg128 (largest tg move: arm64 Q8_0, 57.55 vs 55.45, +3.8 %, ranges overlap). With a cv of 0.1-2.6 % for an unchanged build, a regression much above about 3 % would have shown up; a smaller one would not.

### Run 1 x64 (EPYC 9V74, 2 threads), tok/s, median (min-max)

| Model | Engine | pp512 | pp cv % | tg128 | tg cv % |
|---|---|---|---|---|---|
| Q4_K_M | bfi A | 214.66 (212.19-215.63) | 0.62 | 58.75 (57.45-59.04) | 1.10 |
| Q4_K_M | bfi B | 213.43 (205.07-217.13) | 2.19 | 58.65 (57.98-58.78) | 0.54 |
| Q4_K_M | llama.cpp prebuilt | 280.05 (278.91-281.52) | 0.35 | 70.57 (69.70-74.16) | 2.49 |
| Q4_K_M | llama.cpp source | 269.21 (265.66-269.43) | 0.60 | 72.06 (70.34-75.03) | 2.53 |
| Q4_K_M | ik_llama.cpp | 419.41 (408.62-422.45) | 1.31 | 70.30 (68.09-72.58) | 2.78 |
| Q8_0 | bfi A | 158.04 (157.13-159.12) | 0.51 | 33.30 (33.23-33.33) | 0.12 |
| Q8_0 | bfi B | 157.42 (155.00-159.27) | 1.16 | 33.16 (32.90-33.34) | 0.48 |
| Q8_0 | llama.cpp prebuilt | 214.15 (211.87-216.42) | 0.75 | 45.53 (44.96-46.84) | 1.53 |
| Q8_0 | llama.cpp source | 208.60 (206.46-211.44) | 0.89 | 45.81 (43.68-47.01) | 2.89 |
| Q8_0 | ik_llama.cpp | 458.17 (452.08-459.34) | 0.64 | 49.58 (49.07-51.43) | 1.84 |
| Bonsai Q1_0 | bfi A | 70.98 (70.97-71.11) | 0.08 | 17.84 (17.45-17.99) | 1.20 |
| Bonsai Q1_0 | bfi B | 70.92 (70.01-71.23) | 0.71 | 17.99 (17.98-18.03) | 0.12 |
| Bonsai Q1_0 | llama.cpp prebuilt | 45.31 (45.23-45.47) | 0.22 | 31.59 (31.50-31.74) | 0.32 |
| Bonsai Q1_0 | llama.cpp source | 44.55 (44.51-44.62) | 0.11 | 31.37 (30.97-31.40) | 0.65 |
| Bonsai Q1_0 | ik_llama.cpp | 76.62 (75.62-76.73) | 0.61 | 44.27 (44.08-44.32) | 0.24 |

### Run 1 arm64 (Neoverse-N2, 4 threads), tok/s, median (min-max)

| Model | Engine | pp512 | pp cv % | tg128 | tg cv % |
|---|---|---|---|---|---|
| Q4_K_M | bfi A | 165.10 (161.27-166.93) | 1.27 | 63.25 (62.37-64.21) | 1.17 |
| Q4_K_M | bfi B | 165.10 (156.42-167.56) | 2.62 | 63.82 (62.77-64.76) | 1.13 |
| Q4_K_M | llama.cpp prebuilt | 142.25 (140.04-143.18) | 0.85 | 76.98 (72.38-79.05) | 3.77 |
| Q4_K_M | llama.cpp source | 137.25 (135.07-137.72) | 0.86 | 75.94 (73.86-80.09) | 3.31 |
| Q4_K_M | ik_llama.cpp | 290.68 (274.51-292.71) | 2.64 | 60.49 (58.51-61.23) | 1.83 |
| Q8_0 | bfi A | 218.34 (211.53-219.96) | 1.72 | 55.45 (54.24-57.13) | 2.42 |
| Q8_0 | bfi B | 219.43 (216.97-220.14) | 0.59 | 57.55 (55.75-58.35) | 1.75 |
| Q8_0 | llama.cpp prebuilt | 167.17 (166.87-168.46) | 0.38 | 76.03 (72.52-78.60) | 3.15 |
| Q8_0 | llama.cpp source | 157.38 (155.82-158.30) | 0.62 | 74.47 (72.10-75.89) | 1.97 |
| Q8_0 | ik_llama.cpp | 314.59 (311.24-317.43) | 0.80 | 73.44 (69.70-76.13) | 3.27 |
| Bonsai Q1_0 | bfi A | 95.06 (94.65-95.54) | 0.33 | 18.53 (18.47-18.54) | 0.15 |
| Bonsai Q1_0 | bfi B | 95.20 (93.80-96.00) | 0.85 | 18.45 (18.43-18.53) | 0.25 |
| Bonsai Q1_0 | llama.cpp prebuilt | 99.94 (99.64-100.21) | 0.21 | 34.68 (34.16-35.29) | 1.22 |
| Bonsai Q1_0 | llama.cpp source | 90.75 (90.68-91.07) | 0.18 | 34.13 (33.75-34.30) | 0.60 |
| Bonsai Q1_0 | ik_llama.cpp | 77.79 (75.99-78.06) | 1.10 | 31.11 (29.84-31.47) | 2.03 |

Run 1 magnitudes (bfi A median ÷ comparator median, in the order prebuilt, source, ik):

- x64 Q4_K_M: pp 0.77, 0.80, 0.51. tg 0.83, 0.82, 0.84.
- x64 Q8_0: pp 0.74, 0.76, 0.34. tg 0.73, 0.73, 0.67.
- x64 Bonsai: pp 1.57, 1.59, 0.93. tg 0.56, 0.57, 0.40.
- arm64 Q4_K_M: pp 1.16, 1.20, 0.57. tg 0.82, 0.83, 1.05.
- arm64 Q8_0: pp 1.31, 1.39, 0.69. tg 0.73, 0.74, 0.76.
- arm64 Bonsai: pp 0.95, 1.05, 1.22. tg 0.53, 0.54, 0.60.
