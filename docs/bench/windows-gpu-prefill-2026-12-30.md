# Qwen3 native GPU prompt processing on Windows, December 30

On one Ryzen 7 7735HS with integrated AMD Radeon Graphics (driver 32.0.21045.35002), sharing an unpacked weight across eight tokens shortened the wait for the first text chunk. Generation after that first chunk was slightly slower in median on all three models. These local observations do not justify changing automatic backend selection or projecting a gain on other GPUs.

The [control](https://github.com/SeanHogg/builderforce-inference/actions/runs/52708570073) and [candidate](https://github.com/SeanHogg/builderforce-inference/actions/runs/52708826931) Windows addons came from CI. Both limited large Windows K-quant prompt submissions to eight tokens. The published 2026.12.30 package includes that limit. The candidate also shared unpacked weights in the native prefill kernel. The browser and single-token kernels stayed unchanged. [GPU kernel checks](https://github.com/SeanHogg/builderforce-inference/actions/runs/52712650276) covered the packed results and partial tiles.

Each row gives minimum / median / maximum from three processes per build, paired in AB, BA, AB order. All used Qwen3 Q4_K_M and explicit native WebGPU with Vulkan. The process peak includes model load and warmup. It does not measure GPU memory. Context was 18,688 tokens for 0.6B and 1.7B, and 14,336 for 4B.

| Model | Build | First text, seconds | Decode, tokens/s | Peak RSS, MiB |
|---|---|---:|---:|---:|
| 0.6B | Control | 20.95 / 25.19 / 32.00 | 5.91 / 7.12 / 8.07 | 4044 / 4044 / 4108 |
| 0.6B | Candidate | 4.80 / 4.87 / 5.72 | 6.83 / 6.83 / 7.96 | 4043 / 4044 / 4044 |
| 1.7B | Control | 135.99 / 137.22 / 156.49 | 2.59 / 2.76 / 2.82 | 5436 / 5451 / 5474 |
| 1.7B | Candidate | 16.23 / 16.78 / 17.40 | 2.58 / 2.72 / 3.61 | 5362 / 5452 / 5457 |
| 4B | Control | 249.15 / 264.01 / 264.91 | 1.20 / 1.21 / 1.22 | 7005 / 7055 / 7108 |
| 4B | Candidate | 49.85 / 50.24 / 50.45 | 1.11 / 1.18 / 1.22 | 6918 / 7015 / 7120 |

Each process warmed up with a different first word. The measured request read 122 tokens with zero prefix hits and streamed 32 tokens at temperature zero. Timing began at chat submission and included reasoning text. Decode counts 31 intervals between first and last chunk. All six measured responses per size had identical text hashes. No device was lost or replaced with a CPU backend. Other workloads were active on this machine, so repeat the comparison on an idle host before using the absolute timings for capacity planning.

The predeclared rule required separate first-text ranges and at least 10% lower median time on two sizes, with no median regression over 5% in first text, decode or peak RSS on any size. All three sizes met the rule. The result does not address the remaining decode bottleneck.
