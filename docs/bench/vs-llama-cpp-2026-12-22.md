# bfi vs llama.cpp, CPU side-by-side, 2026-12-22

**Status: measured, but noisy. Read the "Validity" section before quoting any ratio.**

## Machine

- AMD Ryzen 7 7735HS, 8 cores / 16 threads, 64 GB, AVX2, no AVX-512, Windows 11 Pro 10.0.26300.
- The machine was **shared with other sessions** during the run.
- Idle-load sample before starting (`Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples 5`): 8.1, 4.2, 5.4, 5.8, 3.4 %.
- Load sampled at the start of each benchmark round (average of 3 samples at 2 s):
  - Round 1: 13.1 %
  - Round 2: 100 %
  - Round 3: 59.5 %
- Round 2 ran with the CPU fully saturated by something other than this benchmark. Round 3 was also loaded.

## Engines

| Engine | Version | Notes |
|---|---|---|
| bfi | `bfi 2026.10.14`, `cargo build --release -p bfi` (task said commit 8721e94; the directory is not a git repository, so the commit could not be verified here) | Source unchanged. |
| llama.cpp upstream | tag **b13628**, commit `1415ad311`, prebuilt `llama-b13628-bin-win-cpu-x64.zip` | Latest tag whose Windows assets were complete (b13630 and newer were still uploading, only the CUDA runtime zip existed). Runtime-dispatch CPU backend; it loaded `ggml-cpu-haswell.dll` (AVX2) on this machine. |
| ik_llama.cpp | HEAD `4b410dc16a0a1a2857d2744f7e29f3e4a2145273` (2026-12-22, "sampling: do not sort the whole vocabulary when top_k is off (#3277)"), built locally with MSVC | Measured in a **later session**, see the "ik_llama.cpp" section at the end. The first run skipped it because no C++ toolchain was installed. |

## Models (same file for every engine)

| File | Source | Size (bytes) | SHA256 |
|---|---|---|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | `unsloth/Qwen3-0.6B-GGUF` | 396705472 | `AC2D97712095A558E31573F62F466A3F9D93990898B0EC79D7C974C1780D524A` or `E150ED544DFE6016930C026A93913A5E3184181EBFE6AB2223AE01DD0491784C` (see note) |
| `Qwen3-0.6B-Q8_0.gguf` | `unsloth/Qwen3-0.6B-GGUF` | 639447744 | the other of the two hashes above (see note) |
| `Bonsai-1.7B-Q1_0.gguf` | `prism-ml/Bonsai-1.7B-gguf` (1-bit, Q1_0) | 248302272 | `3D7C6C90DD98717A203ADB22D5EACD2581850E40AA5327E144B97766CAE5F7E3` |

Note: the two Qwen3 hashes were printed by one `Get-FileHash` over `*.gguf`, which truncated the path column. The order was alphabetical (Q4_K_M first, Q8_0 second), so Q4_K_M is `AC2D9771…D524A` and Q8_0 is `E150ED54…1784C`. This is inferred from the ordering, not read off the path column.

Bonsai-1.7B is a different, larger model (1.72 B parameters) than the Qwen3-0.6B pair. Compare it only across engines, not against the Qwen3 rows.

The upstream llama.cpp b13628 **does load and run Q1_0** GGUFs. The expectation that stock llama.cpp rejects PrismML types does not hold for this tag.

## Commands

- bfi: `BFI_THREADS=<8|16> target\release\bfi.exe bench <gguf> --pp 512 --tg 128`
- llama.cpp: `llama-bench.exe -m <gguf> -p 512 -n 128 -t <8|16> -r 1 -o csv`
  - Deviation from the `-r 3` in the brief: I used `-r 1` per invocation and 3 separate round-robin rounds, so the three samples are spread out in time instead of back to back.
- Order: 3 rounds. Within each round: model → threads (8, 16) → engine (bfi, then llama.cpp). Scripts are in the scratchpad (`run-bench.ps1`, `run-bench2.ps1`, `parse.ps1`), raw outputs in `scratchpad\results\`.
- Round 1 was run by `run-bench.ps1`. Its llama.cpp Bonsai t16 run had not finished after about 13 minutes, so I killed it and switched to `run-bench2.ps1` for rounds 2–3, which adds a 420 s timeout on llama-bench runs.

## Results

Units are tokens/s. "n" is the number of completed samples. **max** is added because the spread inside each configuration is large (see Validity), and the max is the sample least disturbed by other load.

### Qwen3-0.6B Q4_K_M

| Engine | Threads | n | pp512 min | pp512 median | pp512 max | tg128 min | tg128 median | tg128 max |
|---|---|---|---|---|---|---|---|---|
| bfi | 8 | 3 | 11.33 | 16.37 | 23.56 | 2.08 | 8.19 | 15.85 |
| bfi | 16 | 3 | 17.04 | 18.47 | 24.54 | 4.53 | 5.87 | 11.58 |
| llama.cpp b13628 | 8 | 3 | 61.23 | 112.80 | 176.87 | 1.19 | 17.10 | 21.46 |
| llama.cpp b13628 | 16 | 2 | 59.79 | 157.00 | 254.20 | 3.39 | 11.34 | 19.30 |
| ik_llama.cpp | 8 / 16 | – | see the ik_llama.cpp section at the end (separate, later run) | | | | | |

Ratio bfi ÷ llama.cpp, each engine at its best thread count:

| Basis | pp512 | tg128 |
|---|---|---|
| median | 0.12× (18.47 / 157.00) | 0.48× (8.19 / 17.10) |
| max | 0.10× (24.54 / 254.20) | 0.74× (15.85 / 21.46) |

### Qwen3-0.6B Q8_0

| Engine | Threads | n | pp512 min | pp512 median | pp512 max | tg128 min | tg128 median | tg128 max |
|---|---|---|---|---|---|---|---|---|
| bfi | 8 | 3 | 17.40 | 20.98 | 27.58 | 4.81 | 10.73 | 13.13 |
| bfi | 16 | 3 | 13.89 | 22.56 | 29.10 | 1.53 | 7.48 | 9.41 |
| llama.cpp b13628 | 8 | 3 | 64.34 | 99.41 | 114.35 | 2.42 | 12.67 | 18.75 |
| llama.cpp b13628 | 16 | 2 | 66.78 | 84.83 | 102.87 | 1.80 | 5.45 | 9.10 |
| ik_llama.cpp | 8 / 16 | – | see the ik_llama.cpp section at the end (separate, later run) | | | | | |

| Basis | pp512 | tg128 |
|---|---|---|
| median | 0.23× (22.56 / 99.41) | 0.85× (10.73 / 12.67) |
| max | 0.25× (29.10 / 114.35) | 0.70× (13.13 / 18.75) |

### Bonsai-1.7B Q1_0 (different model, larger than Qwen3-0.6B)

| Engine | Threads | n | pp512 min | pp512 median | pp512 max | tg128 min | tg128 median | tg128 max |
|---|---|---|---|---|---|---|---|---|
| bfi | 8 | 3 | 6.71 | 8.30 | 10.66 | 1.78 | 7.03 | 7.33 |
| bfi | 16 | 3 | 8.83 | 8.88 | 10.54 | 1.75 | 2.19 | 5.61 |
| llama.cpp b13628 | 8 | 3 | 30.97 | 35.90 | 36.20 | 9.51 | 17.14 | 20.19 |
| llama.cpp b13628 | 16 | 2 | 31.78 | 35.10 | 38.42 | 1.60 | 1.94 | 2.28 |
| ik_llama.cpp | 8 / 16 | – | see the ik_llama.cpp section at the end (separate, later run) | | | | | |

| Basis | pp512 | tg128 |
|---|---|---|
| median | 0.25× (8.88 / 35.90) | 0.41× (7.03 / 17.14) |
| max | 0.28× (10.66 / 38.42) | 0.36× (7.33 / 20.19) |

Not-completed runs: llama.cpp Bonsai t16 round 1 was killed after about 13 minutes with no result; llama.cpp Q4_K_M t16 round 2 and Q8_0 t16 round 2 hit the 420 s timeout with no result. That is why those rows have n=2. The ik_llama.cpp ratio is "not run".

## bfi bench caveats

- `bfi bench` computes `tg = 128 / elapsed` for a greedy generation from the prompt "Hi" with `max_tokens=128`. If generation stops early at end-of-text, the figure still divides by 128, so tg would be overstated. I did not change the source and the command does not print the generated token count, so the actual count per run is **not recorded**. Treat bfi tg as an upper bound.
- bfi pp is measured as `512 / elapsed` for a prompt of "The " repeated 512 times with `max_tokens=1`. That time includes tokenization and one decoded token; the real tokenized length was not checked. llama-bench pp512 is exactly 512 tokens with no sampling.
- Neither side disables early stop beyond what is above.

## Validity

- The three samples per configuration differ by up to 20× (for example llama.cpp Q4_K_M t8 tg128: 21.46, 1.19, 17.10; bfi Q4_K_M t8 tg128: 15.85, 2.08, 8.19). The spread tracks the round-start load (13 % / 100 % / 60 %), so the spread is mostly other processes on the machine, not either engine.
- 16-thread runs are the worst affected. All three failures to finish were llama.cpp at 16 threads, and the llama.cpp 16-thread tg numbers in rounds 2–3 are 1.6 to 3.4 tok/s. 16 threads on an 8-core machine that is also running other work is a bad case for any thread-pool barrier design. I did not run bfi 16-thread under controlled load either, so I cannot tell whether bfi is more or less sensitive.
- Round 1 (13 % load) is the closest to a clean sample. In round 1: Q4_K_M t8 bfi 23.56 / 15.85 vs llama.cpp 176.87 / 21.46 (pp / tg), Q8_0 t8 27.58 / 13.13 vs 114.35 / 18.75, Bonsai t8 10.66 / 7.33 vs 35.90 / 17.14. Even this round was not on an idle machine.
- These numbers support the direction and rough size of the gap. They do not support a precise "X times" claim. A re-run on a quiet machine is needed before one is published.
- The best llama.cpp decode figure for Qwen3-0.6B Q4_K_M (21.46 tok/s) is lower than I would expect from an idle 8-core Zen 3+. I did not verify against an idle run.

## Reading

On this noisy machine, bfi is behind upstream llama.cpp on every model and metric. The prefill gap is much bigger than the decode gap: bfi pp512 is roughly 0.10–0.25× of llama.cpp (about 4–10× slower), with the widest gap on Q4_K_M, where llama.cpp reaches 113–254 tok/s against bfi's 16–25. Decode (tg128) is closer at about 0.4–0.85× on medians (0.36–0.74× on maxima), with Q8_0 closest and the 1-bit Bonsai model furthest from parity. Prefill is therefore the main thing to fix. Decode is within roughly 1.2–2.5× on medians, but bfi's tg figure may be inflated by the divide-by-128 quirk, so the real decode gap could be larger. The ik_llama.cpp comparison is in the section below. No "X times faster" claim is supported by this data; the data says bfi is slower on this hardware.

## ik_llama.cpp (added later the same day)

**The bfi numbers above are from the earlier run, unchanged. bfi Phase 2 will be re-measured separately.** This section compares only ik_llama.cpp against llama.cpp b13628, measured together in the same rounds.

### Toolchain and build

- Installed system-wide (user-approved): `winget install --id Microsoft.VisualStudio.2022.BuildTools` with `--override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`. It ran without an elevation prompt and succeeded (MSVC 14.44.35207). The BuildTools install ships no cmake; I used the pip `cmake` and `ninja` already in the scratch folder.
- Build, from the x64 Developer environment (`vcvars64.bat`), MSVC `cl` (clang-cl was not needed):
  `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF` then `cmake --build build --target llama-bench -j 8`.
- Commit `4b410dc16a0a1a2857d2744f7e29f3e4a2145273`. The compile flags carry `/arch:AVX2` (from `GGML_NATIVE`), with the iqk matmul and flash-attention kernels on (`GGML_IQK_MUL_MAT=ON`, `GGML_IQK_FLASH_ATTENTION=ON`). The `GGML_AVX2` cache option itself reads OFF, and MSVC `/arch:AVX2` does not define `__FMA__`/`__F16C__`, so some FMA/F16C-guarded paths may be compiled out. A clang-cl or GCC build could be faster. This is a possible handicap for ik, not verified.
- ik's CSV output is broken on this build (a NUL byte in `cpu_info` truncates each row), so both engines were run with `-o md` this time instead of `-o csv`.

### Method

Same models, `-p 512 -n 128`, threads 8 and 16, `-r 1`. 3 rounds, ik_llama.cpp and llama.cpp b13628 back to back in each cell. Order within a cell: ik first in round 1, llama.cpp first in rounds 2 and 3. The 420 s per-cell timeout applied; none timed out. bfi was not run. Round-start CPU load (average of 3 samples at 2 s): **round 1 40.3 %, round 2 36 %, round 3 51.4 %**. Another agent was compiling Rust on this machine throughout, so none of this is an idle-machine result.

ik_llama.cpp **loads and runs the Bonsai Q1_0 file** (it printed numbers for all three rounds at both thread counts).

Defaults differ: ik's `llama-bench` defaults to flash attention on, llama.cpp's to auto. Each engine was run with its own defaults, as in the earlier run.

### Results (tokens/s, n = 3 per cell, all completed)

| Model | Threads | Engine | pp512 min / med / max | tg128 min / med / max |
|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 8 | ik | 164.90 / 168.15 / 171.73 | 15.47 / 15.84 / 20.69 |
| | 8 | llama.cpp | 165.09 / 170.72 / 184.50 | 15.09 / 22.33 / 23.14 |
| | 16 | ik | 61.45 / 129.45 / 132.18 | 2.19 / 4.50 / 15.97 |
| | 16 | llama.cpp | 36.75 / 114.71 / 224.36 | 3.36 / 10.17 / 13.72 |
| Qwen3-0.6B Q8_0 | 8 | ik | 102.19 / 158.94 / 167.13 | 9.91 / 14.54 / 17.01 |
| | 8 | llama.cpp | 81.32 / 105.00 / 111.60 | 10.15 / 14.13 / 18.38 |
| | 16 | ik | 47.81 / 99.84 / 192.47 | 1.65 / 9.88 / 14.77 |
| | 16 | llama.cpp | 95.74 / 135.02 / 141.43 | 7.22 / 8.12 / 10.40 |
| Bonsai-1.7B Q1_0 | 8 | ik | 44.81 / 54.29 / 55.71 | 14.46 / 20.99 / 22.04 |
| | 8 | llama.cpp | 34.82 / 39.24 / 40.85 | 14.15 / 17.02 / 19.23 |
| | 16 | ik | 52.54 / 53.88 / 55.54 | 8.96 / 16.00 / 20.45 |
| | 16 | llama.cpp | 48.64 / 51.24 / 56.53 | 8.61 / 10.56 / 12.33 |

### Ratio ik ÷ llama.cpp (median of n = 3, each engine at its best thread count by median)

| Model | pp512 | tg128 |
|---|---|---|
| Qwen3-0.6B Q4_K_M | 0.98× (168.15 / 170.72, t8 both) | 0.71× (15.84 / 22.33, t8 both) |
| Qwen3-0.6B Q8_0 | 1.18× (158.94 t8 / 135.02 t16) | 1.03× (14.54 / 14.13, t8 both) |
| Bonsai-1.7B Q1_0 | 1.06× (54.29 t8 / 51.24 t16) | 1.23× (20.99 / 17.02, t8 both) |

At equal threads (t8): Q8_0 pp512 is 1.51× and Bonsai pp512 is 1.38×.

### What this does and does not show

- On this machine, with this MSVC build, ik_llama.cpp is **not** a large multiple faster than llama.cpp b13628. Medians are within about 0.7×–1.5× of each other, and it is slower on Q4_K_M decode. It is faster on prefill for Q8_0 and Q1_0 at 8 threads (about 1.4–1.5×) and on Bonsai decode (about 1.2×).
- The within-cell spread is large (for example llama.cpp Q4_K_M t16 pp512 ranges 36.75 to 224.36, ik Q4_K_M t16 tg128 2.19 to 15.97). With n = 3 and 36–51 % background load, most of these ratios are inside the noise. Only the t8 Q8_0 and Bonsai prefill advantages are consistent across all three rounds for both engines, and even those are three samples.
- The 0.6B Qwen3 models are small enough that thread-sync overhead and the shared machine dominate decode. Claims about ik's published gains (larger models, quantisations it has special kernels for, and AVX-512/clang-built binaries) are not tested here.
- Against bfi's earlier numbers (a different load, so only the direction is meaningful): bfi was about 0.10–0.25× of llama.cpp on pp512, and ik is not meaningfully faster than llama.cpp here, so on this evidence the gap to ik is about the same size as the gap to llama.cpp. Re-measure bfi Phase 2 in the same rounds before quoting any "X times" figure.
- Raw outputs: `scratchpad\results-ik2\` (md tables per cell) and `load.txt`; the first, CSV-based attempt (`results-ik\`) was discarded because the CSV was truncated.
