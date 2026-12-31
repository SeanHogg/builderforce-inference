# CPU prompt reading in BFI 2026.12.33

[Run 52893997800](https://github.com/SeanHogg/builderforce-inference/actions/runs/52893997800) compared [BFI 830913df](https://github.com/SeanHogg/builderforce-inference/commit/830913df6a0ecdf520dbffd934b3a2f5ec7cf7b3) with llama.cpp b13628 (official binary and source build) and ik_llama.cpp 4b410dc16a0a. All builds processed exactly **512 prompt tokens**, including Qwen3 1.7B and 4B.

Each CLI generated its own synthetic input. BFI's repeated text includes a trailing space, so the [harness](https://github.com/SeanHogg/builderforce-inference/blob/6a8d8cb52e03b2c7c4f3602d84eb3d400ceeb8a7/bench/exact-prompt.mjs) requested `--pp 511` and required `ppPromptTokens == 512`. It required exactly one `pp512` row from each llama-bench build. The results measure prompt throughput only. For chat latency and decode rates under the separate BFI CPU group experiment, see [prompt processing and recurrent state](../design/prompt-state.md).

The [workflow](https://github.com/SeanHogg/builderforce-inference/blob/6a8d8cb52e03b2c7c4f3602d84eb3d400ceeb8a7/.github/workflows/exact-prompt-33.yml) pinned five GGUF files by revision and SHA-256. Each job ran seven interleaved rounds per file and build. The harness rejected failed samples and runs with more than 25% other CPU load before, during or after timing. Each cell shows median prompt tokens/s (minimum–maximum) and the number of clean rounds. A speed claim requires at least three clean rounds for each build and non-overlapping ranges in the same job.

## Intel Xeon 6975P-C · 2 threads

[Linux x64 job](https://github.com/SeanHogg/builderforce-inference/actions/runs/52893997800/job/163752643605)

BFI's lowest prompt rate exceeded the highest rate of all three comparison builds on Qwen3 1.7B and 4B, Qwen3 0.6B Q8_0 and Bonsai 1.7B. On Qwen3 0.6B Q4_K_M, BFI exceeded both llama.cpp builds and overlapped ik_llama.cpp.

| Model | BFI | llama.cpp official | llama.cpp source | ik_llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3-0.6B-Q4_K_M | 541.25 (492.78–543.79) · 7 | 449.58 (445.31–451.88) · 7 | 477.70 (473.10–478.50) · 7 | 499.52 (447.91–505.74) · 7 |
| Qwen3-0.6B-Q8_0 | 606.69 (604.13–609.78) · 7 | 476.59 (444.55–477.21) · 7 | 479.95 (465.51–481.76) · 7 | 587.95 (581.14–592.64) · 7 |
| Qwen3-1.7B-Q4_K_M | 259.88 (256.86–261.66) · 7 | 185.19 (180.67–187.30) · 7 | 201.67 (193.11–202.91) · 7 | 209.13 (208.61–209.76) · 7 |
| Qwen3-4B-Q4_K_M | 109.56 (107.47–112.41) · 7 | 73.35 (71.58–74.19) · 7 | 80.55 (80.16–81.09) · 7 | 82.00 (81.13–82.36) · 7 |
| Bonsai-1.7B-Q1_0 | 315.78 (314.68–317.46) · 7 | 46.44 (46.15–46.68) · 7 | 46.34 (46.19–46.64) · 7 | 69.40 (69.36–69.60) · 7 |

## Neoverse-V3 · 4 threads

[Linux arm64 job](https://github.com/SeanHogg/builderforce-inference/actions/runs/52893997800/job/163752644063)

On each of the five models, BFI's lowest prompt rate exceeded the highest rate of each comparison build.

| Model | BFI | llama.cpp official | llama.cpp source | ik_llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3-0.6B-Q4_K_M | 461.92 (459.31–463.98) · 7 | 150.03 (148.44–151.97) · 7 | 150.76 (148.65–151.33) · 7 | 318.87 (318.13–319.39) · 7 |
| Qwen3-0.6B-Q8_0 | 468.94 (463.05–470.60) · 7 | 184.46 (180.33–185.33) · 7 | 181.38 (179.01–183.56) · 7 | 337.98 (332.80–338.97) · 7 |
| Qwen3-1.7B-Q4_K_M | 195.74 (190.75–199.11) · 7 | 77.44 (76.69–77.74) · 7 | 77.91 (77.86–78.18) · 7 | 121.72 (108.25–122.03) · 7 |
| Qwen3-4B-Q4_K_M | 80.63 (80.13–81.11) · 7 | 29.82 (29.69–30.12) · 7 | 30.27 (30.23–30.36) · 7 | 47.25 (47.06–47.40) · 7 |
| Bonsai-1.7B-Q1_0 | 199.20 (188.87–200.95) · 7 | 105.25 (104.04–105.72) · 7 | 101.50 (100.90–102.51) · 7 | 77.89 (77.74–77.93) · 7 |

## Package and embedding checks

[CLI release 2026.12.33](https://github.com/SeanHogg/builderforce-inference/releases/tag/bfi-v2026.12.33) points to the same commit. The comparison built a fresh CPU CLI with `cargo build --release --locked -p bfi`. The published CLI additionally enables WebGPU.

[Release 52888233480](https://github.com/SeanHogg/builderforce-inference/actions/runs/52888233480) published [bfi-node](https://www.npmjs.com/package/@seanhogg/bfi-node/v/2026.12.33) and [bfi-web](https://www.npmjs.com/package/@seanhogg/bfi-web/v/2026.12.33) from the measured commit. Both npm tarballs passed registry integrity checks. The four native addons and both JavaScript and WebAssembly variants matched the SHA-256 hashes of the corresponding CI files.

[Qwen3-Embedding 0.6B parity](https://github.com/SeanHogg/builderforce-inference/actions/runs/52888233470) compared 28 inputs. Native BFI and llama.cpp had a minimum cosine of 0.999239 and a mean of 0.999642. The minimum cosine against the native runtime was 1.000000 for Node and 0.999366 for the browser. The browser missed the 0.9999 vector threshold even though token counts, cuts and revisions passed. Keep native `r3` and browser `r3-web` indexes separate.

[Native Bonsai compatibility](https://github.com/SeanHogg/builderforce-inference/actions/runs/52893797786) tested the **4B embedding model**, separate from the **1.7B prompt benchmark**. The minimum cosine against the first native `r4` release, [194ced52](https://github.com/SeanHogg/builderforce-inference/commit/194ced52da6f76f2fc5f475ddb7391bc64fd34e3), was 1.00000000 to eight decimal places across 28 texts on each host. Both the EPYC 9V74 with two threads and Neoverse N2 with four threads passed the 0.9999 threshold. This check covers native `r4` vectors only.
