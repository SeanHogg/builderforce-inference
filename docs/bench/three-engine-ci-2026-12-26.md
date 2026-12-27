# CPU comparison for bfi 194ced52

This compares the CPU CLI built from release commit `194ced52` with the official llama.cpp binary, a source build of the same version and ik_llama.cpp. The [later Node addon changes](chat-cpu-2026-12-26.md) are outside this comparison.

- On Xeon 6975P-C with two threads, bfi’s fixed-token decode range was above all three references for four of five models. Qwen3-0.6B Q8_0 overlapped both llama.cpp builds.
- On Neoverse N2 with four threads, bfi’s fixed-token range was above all three on all five models. On both machines, bfi’s minimum prompt rate exceeded each reference maximum in the main run.
- The command requested pp512. The separate count check found **513 actual bfi tokens** on every model because the repeated text included a trailing space. The other builds read 512. For equal token counts see the [512-token follow-up](#prompt-reading-at-exactly-512-tokens). Each engine uses its own synthetic input. The tables measure isolated throughput and do not predict the latency of a complete agent turn.

[Run 52046840864](https://github.com/SeanHogg/builderforce-inference/actions/runs/52046840864) used interleaved rounds without speculative decoding. Each cell shows minimum / median / maximum tokens per second (sample count). A dash means insufficient samples.

The prompt count comes from the separate bfi token check. Engine tg128 includes greedy sampling. For like-for-like tg128_lb compare the bfi fixed-token column with the three llama-bench columns. These start with an empty cache and skip sampling.

Compare only within a job. A difference requires strictly separated ranges. Failed, invalid and loaded runs are excluded. Short generation excludes only the affected decode timing.

## ubuntu-24.04 (x64) · Intel(R) Xeon(R) 6975P-C · 2 threads

bfi 194ced52, official and source llama.cpp b13628, ik_llama.cpp 4b410dc16a0a. 7 rounds per build. Ranges require 3 clean samples.

### Prompt reading (pp512)

| Model | bfi tokens read | bfi | Official | Source | ik |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 513 | 543.28 / 554.44 / 559.46 (7) | 417.45 / 439.85 / 443.62 (7) | 433.67 / 463.73 / 471.78 (7) | 485.34 / 491.37 / 497.28 (7) |
| Qwen3-0.6B-Q8_0 | 513 | 591.60 / 623.97 / 635.60 (7) | 452.45 / 463.58 / 467.03 (7) | 447.87 / 469.79 / 473.44 (7) | 560.38 / 581.01 / 583.00 (7) |
| Qwen3-1.7B-Q4_K_M | 513 | 245.61 / 251.46 / 260.83 (7) | 174.89 / 179.34 / 185.42 (7) | 189.26 / 195.14 / 199.51 (7) | 200.39 / 207.33 / 207.80 (7) |
| Qwen3-4B-Q4_K_M | 513 | 101.57 / 103.50 / 106.38 (7) | 69.11 / 72.00 / 73.11 (7) | 76.35 / 77.48 / 78.70 (7) | 80.46 / 80.84 / 81.86 (7) |
| Bonsai-1.7B-Q1_0 | 513 | 311.53 / 332.99 / 339.75 (7) | 43.82 / 45.62 / 46.15 (7) | 44.73 / 45.84 / 46.22 (7) | 67.30 / 68.95 / 69.06 (7) |

### Decode (tg128 and tg128_lb)

| Model | bfi engine | bfi fixed token | Official | Source | ik |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 62.56 / 65.14 / 66.31 (7) | 62.81 / 65.77 / 67.53 (7) | 38.05 / 39.26 / 40.75 (7) | 39.67 / 40.37 / 41.64 (7) | 26.36 / 27.30 / 29.36 (7) |
| Qwen3-0.6B-Q8_0 | 47.13 / 49.69 / 50.87 (7) | 48.24 / 49.64 / 50.44 (7) | 45.78 / 47.51 / 48.55 (7) | 44.48 / 47.97 / 49.23 (7) | 34.93 / 36.68 / 37.40 (7) |
| Qwen3-1.7B-Q4_K_M | 24.39 / 25.03 / 25.80 (7) | 24.27 / 25.21 / 25.82 (7) | 15.68 / 16.22 / 16.43 (7) | 15.64 / 16.58 / 16.66 (7) | 10.26 / 10.64 / 10.88 (7) |
| Qwen3-4B-Q4_K_M | 11.06 / 11.26 / 11.40 (7) | 11.11 / 11.28 / 11.53 (7) | 7.63 / 7.89 / 8.02 (7) | 7.74 / 7.92 / 8.02 (7) | 4.87 / 4.98 / 5.02 (7) |
| Bonsai-1.7B-Q1_0 | 49.42 / 51.32 / 51.71 (7) | 49.67 / 51.53 / 51.86 (7) | 18.59 / 19.25 / 19.76 (7) | 19.36 / 19.84 / 20.21 (7) | 17.54 / 18.27 / 18.55 (7) |

No missing, failed, invalid, loaded or short samples among the four builds.

## ubuntu-24.04-arm (arm64) · Neoverse-N2 · 4 threads

bfi 194ced52, official and source llama.cpp b13628, ik_llama.cpp 4b410dc16a0a. 7 rounds per build. Ranges require 3 clean samples.

### Prompt reading (pp512)

| Model | bfi tokens read | bfi | Official | Source | ik |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 513 | 454.53 / 463.31 / 467.56 (7) | 142.06 / 142.94 / 143.73 (7) | 134.47 / 138.35 / 138.78 (7) | 291.42 / 295.31 / 297.62 (7) |
| Qwen3-0.6B-Q8_0 | 513 | 466.39 / 472.90 / 473.53 (7) | 168.00 / 168.57 / 170.35 (7) | 158.23 / 159.52 / 160.91 (7) | 319.78 / 321.53 / 322.85 (7) |
| Qwen3-1.7B-Q4_K_M | 513 | 185.27 / 190.23 / 193.53 (7) | 78.00 / 78.70 / 78.95 (7) | 76.92 / 77.51 / 77.57 (7) | 114.71 / 115.14 / 116.00 (7) |
| Qwen3-4B-Q4_K_M | 513 | 73.10 / 74.00 / 74.25 (7) | 30.23 / 30.57 / 30.61 (7) | 30.03 / 30.14 / 30.18 (7) | 44.53 / 44.67 / 45.04 (7) |
| Bonsai-1.7B-Q1_0 | 513 | 197.87 / 200.65 / 203.61 (7) | 101.01 / 101.36 / 101.66 (7) | 91.66 / 91.89 / 92.33 (7) | 78.34 / 78.47 / 78.63 (7) |

### Decode (tg128 and tg128_lb)

| Model | bfi engine | bfi fixed token | Official | Source | ik |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 100.86 / 107.75 / 109.73 (7) | 101.73 / 107.16 / 110.33 (7) | 79.06 / 81.43 / 82.82 (7) | 78.74 / 80.55 / 82.10 (7) | 60.93 / 62.12 / 62.96 (7) |
| Qwen3-0.6B-Q8_0 | 94.88 / 97.11 / 97.96 (7) | 94.83 / 96.70 / 98.72 (7) | 81.76 / 82.61 / 83.90 (7) | 75.30 / 80.18 / 82.17 (7) | 75.64 / 79.91 / 81.15 (7) |
| Qwen3-1.7B-Q4_K_M | 43.65 / 44.61 / 44.98 (7) | 44.00 / 44.62 / 44.96 (7) | 33.46 / 34.41 / 34.55 (7) | 34.04 / 34.27 / 34.95 (7) | 21.66 / 24.28 / 24.49 (7) |
| Qwen3-4B-Q4_K_M | 19.86 / 20.19 / 20.55 (7) | 19.78 / 20.19 / 20.53 (7) | 16.29 / 16.60 / 16.65 (7) | 16.11 / 16.34 / 16.52 (7) | 10.79 / 10.96 / 11.01 (7) |
| Bonsai-1.7B-Q1_0 | 44.79 / 45.75 / 46.59 (7) | 45.31 / 45.97 / 46.38 (7) | 34.58 / 35.37 / 35.72 (7) | 34.50 / 34.82 / 35.00 (7) | 31.37 / 31.68 / 32.19 (7) |

No missing, failed, invalid, loaded or short samples among the four builds.

## Long prompts and memory

The separate length sweep used Qwen3-0.6B. These rows show the requested 2,048-token setting. The workflow counted actual tokens separately only for pp512. Each rate is the median (minimum–maximum) in tokens/s across seven rounds. Peak memory is the median maximum resident set in MiB, as measured by GNU time. It covers the entire process, including the one generated token for bfi (`--tg 1`). The llama-bench commands used `-n 0`.

| CPU | Threads | Format | bfi | ik_llama.cpp | bfi / ik peak MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Xeon 6975P-C | 2 | Q4_K_M | 317.0 (311.4–319.6) | 341.0 (338.9–345.1) | 990 / 709 |
| Xeon 6975P-C | 2 | Q8_0 | 333.0 (328.4–346.5) | 382.1 (379.5–386.0) | 1297 / 941 |
| Neoverse N2 | 4 | Q4_K_M | 242.7 (240.4–243.4) | 217.5 (216.3–218.0) | 991 / 707 |
| Neoverse N2 | 4 | Q8_0 | 246.2 (244.6–248.2) | 229.0 (227.1–231.5) | 1296 / 938 |

At this length ik led on the Xeon and bfi led on the N2. Both machines used more peak memory for bfi than for ik. The next profiling target is long x64 prompts.

The two main jobs each recorded 210 valid samples across six builds, including the older bfi control and a llama.cpp build with repacking disabled. The two control builds are omitted from the main tables. In the separate length sweep the older bfi control at `cd67a87` did not support `--metrics-json`, leaving 42 missing samples per machine for that control. No historical comparison is drawn from those missing rows.

## Prompt reading at exactly 512 tokens

[Run 52056710316](https://github.com/SeanHogg/builderforce-inference/actions/runs/52056710316) repeated the prompt comparison with the same engine versions and model files. With `--pp 511 --tg 1 --metrics-json`, bfi repeated the text 511 times and reported exactly 512 prompt tokens in all 70 measurements. All 210 llama-bench rows also reported 512 tokens. Each engine used its own synthetic input. Each cell shows minimum / median / maximum prompt tokens/s over seven clean interleaved rounds.

The x64 runner changed from a Xeon 6975P-C to a Xeon Platinum 8573C, so the two runs cannot isolate the effect of one token. On the 8573C, bfi trailed ik on Qwen3-1.7B Q4_K_M. On Qwen3-0.6B Q4_K_M, the gap between bfi’s minimum and ik’s maximum was just 0.02 tokens/s (398.75 vs 398.73). On the N2, bfi’s minimum exceeded all three reference maxima on every model.

| CPU (threads) | Model | bfi | Official | Source | ik |
| --- | --- | --- | --- | --- | --- |
| Xeon 8573C (2) | Qwen3-0.6B-Q4_K_M | 398.75 / 403.37 / 408.14 | 235.89 / 236.89 / 237.87 | 238.00 / 238.78 / 239.18 | 356.20 / 396.90 / 398.73 |
| Xeon 8573C (2) | Qwen3-0.6B-Q8_0 | 476.81 / 482.22 / 490.11 | 148.99 / 150.31 / 150.52 | 150.34 / 151.29 / 151.84 | 463.19 / 463.85 / 466.05 |
| Xeon 8573C (2) | Qwen3-1.7B-Q4_K_M | 160.25 / 162.46 / 164.35 | 90.08 / 90.29 / 90.42 | 88.76 / 89.72 / 89.83 | 168.44 / 168.78 / 170.01 |
| Xeon 8573C (2) | Qwen3-4B-Q4_K_M | 69.49 / 69.80 / 70.38 | 34.91 / 34.97 / 35.00 | 34.63 / 34.76 / 34.79 | 65.78 / 66.16 / 66.64 |
| Xeon 8573C (2) | Bonsai-1.7B-Q1_0 | 197.96 / 199.36 / 201.21 | 34.89 / 35.10 / 35.17 | 35.00 / 35.07 / 35.12 | 51.06 / 53.07 / 53.26 |
| Neoverse N2 (4) | Qwen3-0.6B-Q4_K_M | 465.41 / 468.10 / 473.11 | 140.11 / 142.94 / 145.32 | 137.86 / 138.83 / 139.61 | 212.67 / 297.76 / 299.40 |
| Neoverse N2 (4) | Qwen3-0.6B-Q8_0 | 471.94 / 475.84 / 482.50 | 166.89 / 169.85 / 170.70 | 158.71 / 160.54 / 161.39 | 320.76 / 322.97 / 324.22 |
| Neoverse N2 (4) | Qwen3-1.7B-Q4_K_M | 191.58 / 194.97 / 197.45 | 77.67 / 78.24 / 78.84 | 77.37 / 77.82 / 78.19 | 114.84 / 115.83 / 116.49 |
| Neoverse N2 (4) | Qwen3-4B-Q4_K_M | 74.59 / 75.35 / 76.61 | 30.26 / 30.33 / 30.64 | 30.11 / 30.20 / 30.26 | 44.79 / 45.20 / 45.25 |
| Neoverse N2 (4) | Bonsai-1.7B-Q1_0 | 201.63 / 206.11 / 208.54 | 101.55 / 101.90 / 102.15 | 92.14 / 92.39 / 92.80 | 78.48 / 78.58 / 78.86 |
