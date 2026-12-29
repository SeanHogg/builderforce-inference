# Qwen3 on a Core Ultra 7 165H under Windows

One Windows 11 laptop with 22 logical processors, AVX2 and AVX-VNNI, no AVX-512, under normal
desktop load. BFI against llama.cpp only: ik_llama.cpp has no result (see the end). One noisy
machine: do not quote these figures as a general speed claim.

**Result:** with the AVX2 kernels, BFI decodes faster than llama.cpp on all three models. At
prompt reading it is slower on 0.6B and within spread on 1.7B and 4B, its median below
llama.cpp's on every model.

- **BFI rows:** before the change to `crates/bfi-core/src/simd/x86/grouped.rs`.
- **BFI groups:** Q4_K and Q6_K weights stored in groups.
- **BFI groups + AVX2 kernels:** also `attn256.rs` and `exp256.rs` in the same folder: attention
  over several query rows, softmax, SwiGLU and the activation quantizer on 8 lanes. The tests
  compare attention with the per-pair AVX2 kernels and the other operations with scalar loops.
  Two greedy generations on 0.6B matched BFI rows byte for byte.
- **llama.cpp:** the official Windows build 13628 (1415ad311), on the CPU.

All models are Q4_K_M; 16 threads; `pp512` and `tg128`. Cells are minimum / median / maximum
tokens/s. BFI decode uses the llama-bench method. The script waited for other load to fall to
20% or less, with a limit of 241 one-second waits shared across attempts. If load exceeded 25%
before or after an attempt, the script retried up to six attempts in total, then excluded the
sample if load was still high. 0.6B has one run of 5 rounds. For 1.7B and 4B the tables pool
two runs of 3 rounds each, with all four engines in both.

## Qwen3-0.6B

| Engine | Clean rounds | Prompt reading | Decode |
| --- | --- | --- | --- |
| BFI rows | 5 | 501.32 / 536.75 / 560.30 | 87.77 / 105.40 / 107.05 |
| BFI groups | 5 | 381.05 / 500.36 / 557.29 | 81.45 / 113.47 / 119.81 |
| BFI groups + AVX2 kernels | 5 | 613.12 / 626.05 / 650.83 | 113.31 / 118.63 / 121.75 |
| llama.cpp | 5 | 713.05 / 867.24 / 1075.29 | 67.51 / 81.08 / 95.02 |

## Qwen3-1.7B

| Engine | Clean rounds | Prompt reading | Decode |
| --- | --- | --- | --- |
| BFI rows | 5 | 170.94 / 209.60 / 270.17 | 35.61 / 37.42 / 41.74 |
| BFI groups | 5 | 212.55 / 240.53 / 277.36 | 40.76 / 44.70 / 47.70 |
| BFI groups + AVX2 kernels | 4 | 235.26 / 255.75 / 287.56 | 43.86 / 46.84 / 49.07 |
| llama.cpp | 5 | 222.64 / 307.10 / 330.44 | 18.92 / 32.25 / 34.37 |

## Qwen3-4B

| Engine | Clean rounds | Prompt reading | Decode |
| --- | --- | --- | --- |
| BFI rows | 6 | 94.45 / 97.75 / 124.14 | 18.38 / 18.99 / 21.44 |
| BFI groups | 5 | 86.97 / 97.41 / 130.41 | 19.95 / 21.64 / 23.73 |
| BFI groups + AVX2 kernels | 6 | 74.97 / 104.31 / 140.69 | 21.64 / 23.17 / 23.95 |
| llama.cpp | 6 | 103.12 / 108.56 / 135.17 | 8.22 / 14.97 / 16.69 |

## Verdicts

"Faster" only if the slowest run beats the other's fastest, "slower" the reverse, otherwise
within spread.

| BFI groups + AVX2 kernels against | Metric | 0.6B | 1.7B | 4B |
| --- | --- | --- | --- | --- |
| llama.cpp | prompt | slower | within spread | within spread |
| llama.cpp | decode | faster | faster | faster |
| BFI groups | prompt | faster | within spread | within spread |
| BFI groups | decode | within spread | within spread | within spread |
| BFI rows | prompt | faster | within spread | within spread |
| BFI rows | decode | faster | faster | faster |

## Decisions

- **AVX2 kernels: kept.** Never slower than BFI groups, and the median prompt speed is higher on all
  three models.
- **Group layout: kept.** Against BFI rows, prompt reading is within spread on every model, and the
  decode median is higher on 1.7B and 4B. An earlier, incomplete 4B run recorded 88 and 80
  tokens/s for groups in rounds 1 and 2 and 121 for rows in round 1. It is outside the pool.

## Open

- ik_llama.cpp (4b410dc, MinGW GCC) crashed on an aligned AVX stack write, and the machine's
  security software (CrowdStrike) was then reported to be stopping it. It was not run again.
- `weight_layout`, `weight_lock` and `weight_out_of_memory` tests: Windows refused to start them
  ("Access is denied"), so they are left to CI.
- The new kernels also run on CPUs with AVX2, FMA and F16C that lack the AVX-512 VNNI path,
  such as the EPYC 7763. Their speed there is not measured.
