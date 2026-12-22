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
| ik_llama.cpp | HEAD `4b410dc16a0a1a2857d2744f7e29f3e4a2145273` (2026-12-22, "sampling: do not sort the whole vocabulary when top_k is off (#3277)") cloned | **Not run** (see below). |

### ik_llama.cpp: not run, reason

- No prebuilt Windows binaries: the repo's only release is the pre-release `t0002` (2025-07-22) with no assets.
- Building needs CMake and a C++ toolchain. CMake is not installed (I installed `cmake` and `ninja` as pip packages into the scratch folder, not system-wide, and they work).
- The Visual Studio 2022 install on this machine has no usable C++ toolchain. `VC\Auxiliary\Build\vcvarsall.bat` is missing, and `VC\Tools\MSVC\14.44.35207\include` does not exist (no C++ standard headers). `cl.exe` is there but cannot compile C++. No clang or gcc is on PATH.
- Fixing this means installing the C++ workload system-wide, which the task ruled out. Skipped.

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
| ik_llama.cpp | 8 / 16 | – | not run | | | | | |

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
| ik_llama.cpp | 8 / 16 | – | not run | | | | | |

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
| ik_llama.cpp | 8 / 16 | – | not run | | | | | |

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

On this noisy machine, bfi is behind upstream llama.cpp on every model and metric. The prefill gap is much bigger than the decode gap: bfi pp512 is roughly 0.10–0.25× of llama.cpp (about 4–10× slower), with the widest gap on Q4_K_M, where llama.cpp reaches 113–254 tok/s against bfi's 16–25. Decode (tg128) is closer at about 0.4–0.85× on medians (0.36–0.74× on maxima), with Q8_0 closest and the 1-bit Bonsai model furthest from parity. Prefill is therefore the main thing to fix. Decode is within roughly 1.2–2.5× on medians, but bfi's tg figure may be inflated by the divide-by-128 quirk, so the real decode gap could be larger. ik_llama.cpp was not run, so there is no comparison against the faster-CPU-kernel fork. No "X times faster" claim is supported by this data; the data says bfi is slower on this hardware.
