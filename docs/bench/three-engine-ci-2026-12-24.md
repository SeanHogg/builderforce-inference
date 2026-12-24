# bfi vs llama.cpp vs ik_llama.cpp, CPU, CI runners, 2026-12-24

Controlled run on idle GitHub-hosted runners, produced by `.github/workflows/bench-engines.yml` and `bench/engines-bench.mjs`. Run: https://github.com/SeanHogg/builderforce-inference/actions/runs/51521590553 (both jobs green). Artifacts `engines-bench-x64` and `engines-bench-arm64` hold `results.json` and `results.md`; the tables below are copied from them.

Unlike `three-engine-loaded-2026-12-24.md`, this one is a valid comparison: machine busy was at most 1 % (x64) and 5.5 % (arm64) before any single run (cell means 0.1-1.4 %), all 75 runs per job were first attempts, none flagged as loaded, none failed, 5 samples per cell, cv 0.1-3.8 %.

## Runners and what was measured

| | x64 job | arm64 job |
|---|---|---|
| Runner | `ubuntu-24.04`, image ubuntu24 20261129.29.1 | `ubuntu-24.04-arm`, image ubuntu24-arm64 20261213.212.1 |
| CPU | AMD EPYC 9V74, 4 vCPU = 2 physical cores x 2 threads, AVX2 + AVX-512 (incl. VNNI, bf16) | Neoverse-N2, 4 cores, SVE2, i8mm, bf16, dotprod |
| Threads used | **2** (physical cores, from `lscpu -p=CORE,SOCKET`) | **4** |
| gcc | 13.3.0 | 13.3.0 |
| loadavg start / end | 3.27 / 1.82 (during the build the box is busy, bench starts after) | 3.86 / 3.92 |
| machine busy % start / end | 0.5 / 0.1 | 0.9 / 0.4 |

Note on the x64 numbers: the runner is a 2-core slice of a larger AMD EPYC host and has AVX-512, which the Ryzen used earlier does not. Thread count 2 is not comparable with the 8 threads used on the developer machine. Do not compare absolute tok/s across runners or against the earlier docs.

## Commits, builds, commands

- **bfi A**: `d238ad6b9202636ffca54956dfe879686037f309` (the released build).
- **bfi B**: `27bf79d48711bbe6268ae2ba075bd812ff54b299` (main at dispatch time; code-wise this is `250bcd6`, the kernel/helper consolidation, plus the later commits and the bench files).
- Both: `git worktree add` from the repo, `cargo build --release -p bfi --manifest-path <worktree>/Cargo.toml --target-dir <own dir>`, stable Rust, **no RUSTFLAGS** (matches how release.yml ships; SIMD paths are chosen at run time).
- **llama.cpp prebuilt**: tag b13628, `llama-b13628-bin-ubuntu-x64.tar.gz` / `ubuntu-arm64.tar.gz` from the official release (CPU build).
- **llama.cpp source**: tag b13628 built in the job.
- **ik_llama.cpp**: `4b410dc16a0a1a2857d2744f7e29f3e4a2145273` built in the job.
- llama.cpp source and ik_llama.cpp use the same compiler, OpenMP and flags, so the toolchain confound of the Windows run is gone: `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=ON`, target `llama-bench`, gcc 13.3.0. `-DGGML_NATIVE=ON` means the x64 builds use the runner's AVX-512 where the code has such paths.
- Models (public Hugging Face URLs, SHA256 recorded by the job): `Qwen3-0.6B-Q4_K_M.gguf` `ac2d9771...d524a`, `Qwen3-0.6B-Q8_0.gguf` `e150ed54...1784c` (both `unsloth/Qwen3-0.6B-GGUF`), `Bonsai-1.7B-Q1_0.gguf` `3d7c6c90...f7e3` (`prism-ml/Bonsai-1.7B-gguf`). Hashes match the ones from the local runs.
- bfi: `BFI_THREADS=<n> bfi bench <gguf> --pp 512 --tg 128`. llama-bench (all three non-bfi builds): `llama-bench -m <gguf> -p 512 -n 128 -t <n> -r 1`.
- 5 rounds; per round and model the engine order alternates (odd rounds: bfi_a, llamacpp_prebuilt, bfi_b, llamacpp_source, ik_llama; even rounds reversed). A run is redone (max 3 attempts) if the machine was above 25 % busy before or after it; none were.
- Verdict bar: X is "faster" than Y only if min(X) > max(Y), "slower" only if max(X) < min(Y), otherwise "within spread".
- Caveat that still applies: `bfi bench` computes tg as `128 / elapsed`, so if generation stopped early at end-of-text the bfi tg figure is overstated; the generated token count is not printed.

## Results: x64 (ubuntu-24.04, 2 threads), tok/s, median (min-max)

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

## Results: arm64 (ubuntu-24.04-arm, 4 threads), tok/s, median (min-max)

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

## Verdicts (from the artifacts, using the non-overlap bar)

### Did the consolidation (B vs A) move anything?

No. **bfi B vs bfi A is "within spread" on all 3 models, both metrics, both runners (12 of 12).** B ÷ A medians are 0.99-1.01 for pp512 and 0.99-1.04 for tg128 (largest tg move: arm64 Q8_0, 57.55 vs 55.45, +3.8 %, ranges overlap). The cv of an unchanged build is 0.1-2.6 %, so a regression much above about 3 % would have shown up; a smaller one would not.

### bfi A vs the others (B gives the same verdicts on every row)

| Runner | Model | vs llama.cpp prebuilt | vs llama.cpp source | vs ik_llama.cpp |
|---|---|---|---|---|
| x64 | Q4_K_M | pp slower, tg slower | pp slower, tg slower | pp slower, tg slower |
| x64 | Q8_0 | pp slower, tg slower | pp slower, tg slower | pp slower, tg slower |
| x64 | Bonsai Q1_0 | pp **faster**, tg slower | pp **faster**, tg slower | pp slower, tg slower |
| arm64 | Q4_K_M | pp **faster**, tg slower | pp **faster**, tg slower | pp slower, tg **faster** |
| arm64 | Q8_0 | pp **faster**, tg slower | pp **faster**, tg slower | pp slower, tg slower |
| arm64 | Bonsai Q1_0 | pp slower, tg slower | pp **faster**, tg slower | pp **faster**, tg slower |

Magnitudes (bfi A median ÷ comparator median):

- x64 Q4_K_M pp: 0.77 vs prebuilt, 0.80 vs source, 0.51 vs ik. tg: 0.83, 0.82, 0.84.
- x64 Q8_0 pp: 0.74, 0.76, 0.34. tg: 0.73, 0.73, 0.67.
- x64 Bonsai pp: 1.57, 1.59, 0.93. tg: 0.56, 0.57, 0.40.
- arm64 Q4_K_M pp: 1.16, 1.20, 0.57. tg: 0.82, 0.83, 1.05.
- arm64 Q8_0 pp: 1.31, 1.39, 0.69. tg: 0.73, 0.74, 0.76.
- arm64 Bonsai pp: 0.95, 1.05, 1.22. tg: 0.53, 0.54, 0.60.

### Sanity checks on the harness

- llama.cpp prebuilt vs llama.cpp source: prebuilt is "faster" on pp in all six cells (by 2-10 %) and "within spread" or "faster" on tg. Building from source with gcc 13 / `GGML_NATIVE` did not beat the official binary.
- ik_llama.cpp vs llama.cpp source (same toolchain): ik is faster on pp in 5 of 6 cells (x64 pp 1.6-2.2x; arm64 Q4_K_M and Q8_0 pp about 2x) and slower on pp for arm64 Bonsai. It is the fastest pp engine in every cell except arm64 Bonsai.

## Reading

On idle runners, bfi's prefill and decode are both measured, and the two bfi builds are indistinguishable (consolidation: no measured effect beyond about 3 %). Against llama.cpp, bfi decode (tg128) is slower in all 6 cells, by 17-27 % on Q4_K_M/Q8_0 and 43-47 % on Bonsai; the largest gap is Bonsai tg (0.53-0.57x). Prefill is mixed and depends on ISA and model: on x64 bfi is slower than llama.cpp on both Qwen3 quants (0.74-0.80x), faster on Bonsai (about 1.6x); on arm64 bfi is faster than both llama.cpp builds on Q4_K_M and Q8_0 (1.16-1.39x) and about level on Bonsai (0.95x prebuilt, 1.05x source). Against ik_llama.cpp, bfi is slower on prefill in 5 of 6 cells (down to 0.34x on x64 Q8_0) and slower on decode in 5 of 6; the exceptions are arm64 Q4_K_M tg (bfi faster, 1.05x) and arm64 Bonsai pp (bfi faster, 1.22x). Not measured: more than 2 physical cores on x64, the Ryzen target without AVX-512, or any model other than these three. The x64 runner has AVX-512, which the developer machine lacks, so x64 ratios here may not transfer to it.
