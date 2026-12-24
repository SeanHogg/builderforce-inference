# bfi vs llama.cpp vs ik_llama.cpp, CPU, 2026-12-23/24

**Status: NOT a quiet-machine result. The machine never became quiet, so every number below was measured under 60–85 % background CPU load. Do not quote ratios from it. A controlled run on a dedicated CI runner is `three-engine-ci-2026-12-24.md` (when present).**

## Why this is not quiet

- Rule applied: start only after `(Get-CimInstance Win32_Processor).LoadPercentage` < 15 % for 3 consecutive 30 s samples, wait up to 60 min.
- Result: over about 2 hours of polling (368 samples, 22:19 to 00:08), 9 samples were below 15 %, 15 below 25 %, 54 below 50 %, and the mean was 74.5 %. The 3-in-a-row condition was never met (`initial quiet reached=False` after the 60 min cap).
- Other processes seen consuming CPU, none started by this run: node, VS Code (`Code`), grep/find from other sessions, Defender (`MsMpEng`), and a long-lived `pwsh` (PID 24528, over 100 000 CPU-seconds). I did not stop any of them.
- After the cap the per-run gate also failed, so I removed the gating and ran the interleaved sets anyway, recording the total load before and after every run (`runs.csv` in the scratchpad). The "discard and redo if load > 25 %" rule was **not applied**: the mid-run "other processes" sampler returned invalid counter data and was disabled, and nearly every run would have been discarded.
- Mean total load around the runs, per cell, is in the tables (before/after average).

## Machine and versions

AMD Ryzen 7 7735HS, 8C/16T, 64 GB, AVX2, no AVX-512, Windows 11 Pro 10.0.26300. All runs 8 threads (physical cores).

| Engine | Version | Build |
|---|---|---|
| bfi **A** | `d238ad6` (the released build), `bfi 2026.12.23` | `git archive d238ad6`, own export dir, `cargo build --release -p bfi --target-dir <export>\target`, no extra RUSTFLAGS from me |
| bfi **B** | `250bcd6` (current main, "consolidate near duplicates"), `bfi 2026.12.23` | same method, separate export and target dir. It compiled cleanly. |
| llama.cpp | b13628, commit `1415ad311`, prebuilt `llama-b13628-bin-win-cpu-x64.zip` | Official release; loads the haswell (AVX2) backend; OpenMP (libomp). |
| ik_llama.cpp | HEAD `4b410dc16a0a1a2857d2744f7e29f3e4a2145273` (2026-12-22) | Built by me: CMake 4.x + Ninja from pip, **zig 0.17.1 `c++`** (clang) as the compiler because the VS install has no C++ headers; target x86_64-windows-gnu; `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF`, target `llama-bench`. Toolchain (zig, cmake, ninja) lives in the scratchpad only. |

Confounds that are not controlled: ik_llama.cpp is built with a different compiler and without OpenMP; upstream llama.cpp is the official OpenMP build; bfi is a Rust build. Different threading runtimes react differently to a loaded machine.

## Models (same files as the 2026-12-22 doc)

| File | SHA256 |
|---|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | `AC2D97712095A558E31573F62F466A3F9D93990898B0EC79D7C974C1780D524A` (inferred from listing order, see the 2026-12-22 doc) |
| `Qwen3-0.6B-Q8_0.gguf` | `E150ED544DFE6016930C026A93913A5E3184181EBFE6AB2223AE01DD0491784C` (same note) |
| `Bonsai-1.7B-Q1_0.gguf` (a different, larger 1.7 B model) | `3D7C6C90DD98717A203ADB22D5EACD2581850E40AA5327E144B97766CAE5F7E3` |

## Commands

- bfi A / B: `BFI_THREADS=8 <export>\target\release\bfi.exe bench <gguf> --pp 512 --tg 128`
- llama.cpp and ik_llama.cpp: `llama-bench.exe -m <gguf> -p 512 -n 128 -t 8 -r 1` (markdown table output parsed; ik_llama.cpp's `-o csv` output is truncated, so markdown was used for both).
- 5 rounds. Within a round, for each model, the engine order was alternated to interleave A/B: odd rounds `bfi A, llama.cpp, bfi B, ik_llama`; even rounds `bfi B, ik_llama, bfi A, llama.cpp`.
- No run failed or was discarded, 5 samples per cell.
- The `bfi bench` caveat from the 2026-12-22 doc still applies: tg is `128 / elapsed` regardless of how many tokens were actually generated.

## Results (tok/s; median, min–max over 5 rounds; cv = sample std / mean; load = mean total CPU load % just before and after the 5 runs)

### Qwen3-0.6B Q4_K_M

| Engine | pp512 median (min–max) | pp cv | tg128 median (min–max) | tg cv | load |
|---|---|---|---|---|---|
| bfi A d238ad6 | 114.77 (102.40–151.08) | 16.9 % | 21.99 (18.12–26.13) | 14.8 % | 66 |
| bfi B 250bcd6 | 105.19 (76.22–119.34) | 17.1 % | 21.96 (18.38–23.55) | 8.8 % | 82 |
| llama.cpp b13628 | 108.98 (45.38–140.39) | 35.7 % | 9.41 (3.00–18.89) | 67.6 % | 81 |
| ik_llama.cpp | 120.18 (111.04–163.32) | 16.0 % | 20.38 (8.97–25.07) | 42.5 % | 80 |

### Qwen3-0.6B Q8_0

| Engine | pp512 median (min–max) | pp cv | tg128 median (min–max) | tg cv | load |
|---|---|---|---|---|---|
| bfi A | 84.08 (72.94–102.05) | 13.5 % | 13.42 (11.79–15.78) | 11.0 % | 77 |
| bfi B | 80.15 (71.74–100.33) | 14.9 % | 12.74 (9.33–13.83) | 14.8 % | 74 |
| llama.cpp | 90.29 (58.91–107.21) | 21.0 % | 8.71 (6.59–16.50) | 40.7 % | 72 |
| ik_llama.cpp | 136.66 (131.71–153.24) | 6.1 % | 9.42 (8.06–15.50) | 28.7 % | 82 |

### Bonsai-1.7B Q1_0

| Engine | pp512 median (min–max) | pp cv | tg128 median (min–max) | tg cv | load |
|---|---|---|---|---|---|
| bfi A | 44.65 (30.44–53.37) | 19.8 % | 11.31 (8.74–12.82) | 14.6 % | 82 |
| bfi B | 46.19 (32.02–50.31) | 16.1 % | 10.88 (10.25–11.33) | 4.3 % | 77 |
| llama.cpp | 33.69 (23.48–38.04) | 16.6 % | 12.81 (4.62–18.86) | 51.4 % | 72 |
| ik_llama.cpp | 45.51 (39.88–49.91) | 9.1 % | 11.00 (6.15–17.19) | 41.4 % | 78 |

## Verdicts

A verdict is "within spread" when the medians differ by less than the sample ranges overlap. Under this load, a difference smaller than roughly 15–20 % cannot be told apart from noise.

**Consolidation (bfi B vs bfi A), the identical-build spread is the cv column of A/B itself (13–20 % for pp, 4–15 % for tg):**

| Model | pp512 B ÷ A | tg128 B ÷ A | Verdict |
|---|---|---|---|
| Q4_K_M | 0.92 | 1.00 | within spread |
| Q8_0 | 0.95 | 0.95 | within spread |
| Bonsai Q1_0 | 1.03 | 0.96 | within spread |

The consolidation shows no change beyond the spread on any model or metric. This does not prove it is zero-cost: a 5 % effect is far below what this data can resolve. B's pp median is lower on two of the three models, by 5–8 %, which is the sign you would watch for on a quiet re-run.

**bfi (A, the released build) vs llama.cpp:**

- Q4_K_M: pp within spread. tg: bfi median is higher (21.99 vs 9.41) and the ranges barely overlap (llama.cpp max 18.89, bfi min 18.12), but llama.cpp's cv is 68 %, so this reflects how it behaved under load more than a steady-state difference. Not a conclusion.
- Q8_0: pp within spread. tg: bfi median higher (13.42 vs 8.71), ranges overlap, load-dominated.
- Bonsai: pp bfi median higher (44.65 vs 33.69), ranges overlap. tg within spread.

**bfi A vs ik_llama.cpp:**

- Q4_K_M: pp and tg within spread.
- Q8_0: ik_llama.cpp is faster on pp (136.66 vs 84.08; its minimum 131.71 is above bfi's maximum 102.05). tg: bfi median higher (13.42 vs 9.42), ranges overlap.
- Bonsai: pp and tg within spread.

## What this does and does not show

- It shows no difference between the two bfi builds beyond the noise, and it shows the one clear separation measured: ik_llama.cpp's Q8_0 prefill is ahead of bfi's.
- It does not support any statement that bfi is faster or slower than llama.cpp or ik_llama.cpp elsewhere, and it does not replace a quiet-machine run.
- The absolute tok/s here are far above the 2026-12-22 doc (bfi pp 17–29 there, 84–115 here), but that earlier run used an older build under different load, so no speed-up is claimed from the comparison.
- To get a proper result the machine must be quiet: the other sessions and Defender scans need to be idle, then re-run `run-quiet.ps1` unchanged (the scripts and raw outputs are in `C:\Users\seanh\AppData\Local\Temp\claude\s\516219680920\scratchpad\`).
