# AMD without AVX-512: Q4_K and Q6_K in groups (run 51912023545)

Evidence note for the `AmdAvx2` rule in `crates/bfi-core/src/simd/x86/grouped.rs`. The layout and the earlier runs are in
[weight-layout-2026-12-25.md](weight-layout-2026-12-25.md).

| | |
|---|---|
| Run | 51912023545 |
| CPU | one EPYC 7763 in 20 jobs |
| Threads | 2 |
| Rounds | 7 |
| Workflow | `130570e` |
| Code | `44c39ba` |

The speeds of this run are historical: the code is older than the attention changes.

## Results

Tokens/s, median (min-max), as the run's table prints them.

| Model | Engine | pp512 | tg128 |
|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | bfi_gguf | 177.87 (170.15-178.71) | 46.37 (45.80-46.76) |
| Qwen3-0.6B-Q4_K_M | bfi_auto | 179.10 (177.52-180.09) | 64.35 (63.86-65.65) |
| Qwen3-0.6B-Q4_K_M | llamacpp_source | 176.26 (175.10-176.87) | 57.39 (56.58-58.35) |
| Qwen3-0.6B-Q4_K_M | ik_llama | 207.91 (207.00-208.79) | 55.58 (55.07-56.21) |
| Qwen3-0.6B-Q8_0 | bfi_gguf | 133.24 (131.69-134.09) | 47.21 (44.98-47.84) |
| Qwen3-0.6B-Q8_0 | bfi_auto | 139.11 (138.36-139.71) | 47.48 (46.52-48.02) |
| Qwen3-0.6B-Q8_0 | llamacpp_source | 132.77 (131.67-133.50) | 41.61 (41.36-42.37) |
| Qwen3-0.6B-Q8_0 | ik_llama | 183.85 (182.72-184.02) | 43.89 (43.34-44.11) |
| Qwen3-1.7B-Q4_K_M | bfi_gguf | 79.49 (78.65-79.94) | 18.50 (18.17-18.57) |
| Qwen3-1.7B-Q4_K_M | bfi_auto | 80.37 (79.35-80.54) | 25.18 (24.84-25.36) |
| Qwen3-1.7B-Q4_K_M | llamacpp_source | 62.68 (62.37-62.81) | 22.28 (21.71-22.48) |
| Qwen3-1.7B-Q4_K_M | ik_llama | 81.58 (81.09-81.83) | 22.09 (21.92-22.22) |
| Qwen3-4B-Q4_K_M | bfi_gguf | 31.17 (31.07-31.28) | 8.39 (8.31-8.42) |
| Qwen3-4B-Q4_K_M | bfi_auto | 32.02 (31.98-32.12) | 11.41 (11.26-11.48) |
| Qwen3-4B-Q4_K_M | llamacpp_source | 24.07 (23.93-24.09) | 9.83 (9.68-10.10) |
| Qwen3-4B-Q4_K_M | ik_llama | 31.36 (31.28-31.64) | 9.95 (9.86-10.01) |

## Disjoint ranges, Q4_K_M

`bfi_auto` against each other engine, where the min-max ranges do not overlap:

| Against | `bfi_auto` higher | `bfi_auto` lower |
|---|---|---|
| bfi_gguf | tg128: 0.6B, 1.7B, 4B; pp512: 4B | none |
| llamacpp_source | tg128 and pp512: 0.6B, 1.7B, 4B | none |
| ik_llama | tg128: 0.6B, 1.7B, 4B; pp512: 4B | pp512: 0.6B, 1.7B |

`Q8_0` stays in rows under this rule, so it serves as a control. Its pp512 medians still differ by 4.4% (`bfi_gguf`
133.24, `bfi_auto` 139.11), with disjoint ranges and no change of layout. So the 4B Q4_K_M pp512 difference against
`bfi_gguf` (31.17 → 32.02, 2.7%) is not proof of a gain from the layout.
