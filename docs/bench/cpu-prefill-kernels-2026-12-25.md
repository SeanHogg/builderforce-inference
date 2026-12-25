# CPU prefill kernels: 16-row groups, multi-row attention, vector softmax / SwiGLU / quantizer (AI-15, 2026-12-25)

Every number here was measured on GitHub-hosted runners by `cpu-kernels.yml`, one run per
figure, so small differences between two CPUs or two runs mean nothing. Synthetic weights and
activations. The CI logs expire; this page keeps their figures, with run or job id and commit.

The kernel timings are not prompt speeds; those are in the next section, for the first part of this
work only.

What the columns mean (`crates/bfi-core/src/simd/gmacs_tests.rs`), all on one thread:

- **port limit**: the CPU's byte dot on registers only, nothing loaded or stored.
- **8-row / 16-row, L1**: one repacked group and one tile of activations, all in L1. The 8-row
  group is what a prefill ran before; the 16-row group is new. Compare these two with each other.
- **matmul**: a whole `matmul_q`, 1024×1024 weights × 512 tokens, with quantizing, repacking,
  cache misses and stores. Compare it only with another matmul.

## Whole prompts, 16-row groups (commit 1324441)

`bench-engines.yml` run 51758481025: before (5a078bb) and after in one job per CPU, 5 rounds, tok/s,
median (min-max). llama.cpp is b13628, the faster of its prebuilt and source builds; ik_llama.cpp is
4b410dc. 1324441 has the 16-row groups, the vector repack and quantizer, and, on AVX-512 only, the
multi-row attention, softmax and SwiGLU. The later changes on this page are not in it.

| CPU | model, 512 tokens | before | after | llama.cpp | ik_llama.cpp |
|---|---|---|---|---|---|
| EPYC 9V74, 2 threads | Qwen3-0.6B Q4_K_M | 238 (236-239) | 380 (370-383) | 282 (278-283) | 423 (420-424) |
| | Qwen3-0.6B Q8_0 | 222 (222-223) | 431 (428-433) | 216 (213-216) | 455 (453-456) |
| | Bonsai-1.7B Q1_0 (before the rope-scaling fix) | 75.1 (74.9-75.3) | 193 (192-193) | 45.4 (45.4-45.4) | 76.2 (76.0-76.3) |
| Neoverse V3, 4 threads | Qwen3-0.6B Q4_K_M | 218 (216-218) | 370 (368-373) | 151 (151-152) | 319 (318-320) |
| | Qwen3-0.6B Q8_0 | 327 (324-327) | 374 (372-375) | 186 (179-186) | 337 (335-339) |
| | Bonsai-1.7B Q1_0 (before the rope-scaling fix) | 148 (143-149) | 180 (177-181) | 105 (105-106) | 77.8 (77.5-78.0) |

At 2048 tokens, where attention weighs more:

| CPU | model | before | after | llama.cpp (source build) | ik_llama.cpp |
|---|---|---|---|---|---|
| EPYC 9V74 | Q4_K_M | 113 (112-113) | 215 (213-216) | 183 (182-183) | 298 (297-298) |
| | Q8_0 | 109 (109-109) | 230 (230-231) | 156 (155-157) | 315 (314-316) |
| Neoverse V3 | Q4_K_M | 128 (127-129) | 167 (166-169) | 61.3 (61.1-61.4) | 241 (239-241) |
| | Q8_0 | 158 (157-159) | 166 (164-167) | 65.8 (65.5-66.0) | 250 (248-251) |

On these two CPUs bfi leads llama.cpp at 512 tokens on all three models. (On the 9V74 with
Q4_K_M, a llama.cpp built without its load-time repack, which is not how it ships, reached 377
(371-378): level with bfi.) ik_llama.cpp still leads on
the EPYC 9V74 for Q4_K_M and Q8_0, and on both CPUs at 2048 tokens for those two. No Xeon (AMX) and
no Neoverse N2 were in this run. 128 generated tokens were no slower than before in any case.

## GMAC/s

### AMD EPYC 9V45 (Zen 5, AVX-512 VNNI), port limit 575. Run 51753927464, commit e4d0fef

| type | 8-row, L1 | 16-row, L1 | matmul | its ms | repack ms | quantize ms |
|---|---|---|---|---|---|---|
| Q8_0 | 212 | 405 | 336 | 1.60 | 0.017 | 0.209 |
| Q1_0 | 91 | 405 | 338 | 1.59 | 0.010 | 0.209 |
| Q4_K | 162 | 344 | 297 | 1.81 | 0.024 | 0.198 |
| Q5_K | 162 | 358 | 302 | 1.78 | 0.026 | 0.199 |
| Q6_K | 169 | 350 | 305 | 1.76 | 0.020 | 0.199 |

### Arm Neoverse N2 (i8mm), port limit 216. Run 51753927464, commit e4d0fef

| type | 8-row, L1 | 16-row, L1 | matmul | its ms | repack ms | quantize ms |
|---|---|---|---|---|---|---|
| Q8_0 | 80 | 96 | 87 | 6.20 | 0.144 | 0.354 |
| Q1_0 | 80 | 96 | 87 | 6.14 | 0.121 | 0.353 |
| Q4_K | 30 | 91 | 86 | 6.24 | 0.150 | 0.264 |
| Q5_K | 30 | 91 | 86 | 6.25 | 0.154 | 0.265 |
| Q6_K | 32 | 97 | 91 | 5.90 | 0.143 | 0.264 |

The whole matmul before the 16-row groups, on a Neoverse N2 in another job (run 51731435661):
Q8_0 61, Q4_K 29, Q5_K 29, Q6_K 31.

By tokens per register tile (L1, 2 / 4 / 6 / 8): Q8_0 84 / 93 / 87 / 97, Q4_K 78 / 91 / 87 / 84,
Q6_K 81 / 97 / 90 / 87. The tables use 8 for the q8 formats and 4 for the K-quants.

### Other AVX-512 VNNI CPUs, on earlier commits of the same 16-row kernels

| CPU | port limit | type | 8-row, L1 | 16-row, L1 | matmul | repack ms |
|---|---|---|---|---|---|---|
| Intel Xeon 6975P-C (job 159933547838, d720516) | 487 | Q8_0 | 111 | 287 | 224 | 0.030 |
| | | Q4_K | 106 | 226 | 182 | 0.064 |
| | | Q6_K | 114 | 192 | 155 | 0.042 |
| Intel Xeon Platinum 8573C (job 159931542749, 65fc2c4) | 373 | Q8_0 | 86 | 226 | 153 | 0.549 |
| | | Q4_K | 85 | 180 | 141 | 0.243 |
| | | Q6_K | 87 | 150 | 121 | 0.226 |
| AMD EPYC 9V74 (Zen 4) (job 159921163658, 09816d5) | 233 | Q8_0 | 102 | 188 | 143 | 0.508 |
| | | Q4_K | 105 | 142 | 128 | 0.255 |
| | | Q6_K | 110 | 149 | 131 | 0.187 |

The 8573C and 9V74 rows predate the vector repack, so their matmul is not the current one.

### No AVX-512 VNNI: AMD EPYC 7763 (AVX2). Job 159964800947, commit f190a8b

8-row groups only at that commit. L1 / matmul: Q8_0 48 / 46, Q1_0 62 / 54, Q4_K 87 / 73, Q5_K 87 / 73,
Q6_K 82 / 70. Its port limit was not measured.

### Not measured

- Zen 4 (EPYC 9V74) and the two Intel CPUs on the current code: their numbers above are older.
- Older Intel VNNI (Ice Lake, Cascade Lake) and every client CPU, at any commit.
- Softmax and SwiGLU on their own.

## From how many tokens a repacked group pays

`bench/group-thresholds.sh`: group + repack time / 1-row tile time, 3072×1024 weights, medians of 5
interleaved rounds, all of the runner's threads. Below 1 the groups win. No threshold is 8 or less,
so that a speculative decode's short verify batches stay on the tiles. Run 51753927464.

EPYC 9V45 (`AVX512_GROUP_MIN_TOKENS`; the AVX2 and AVX-VNNI tables keep theirs):

| type | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | threshold |
|---|---|---|---|---|---|---|---|---|---|
| q8_0 | 0.25 | 0.17 | 0.15 | 0.13 | 0.13 | 0.12 | 0.11 | 0.11 | 12 |
| q1_0 | 0.19 | 0.14 | 0.13 | 0.12 | 0.12 | 0.11 | 0.11 | 0.10 | 12 |
| pq2 | 4.49 | 2.50 | 1.65 | 1.29 | 0.89 | 0.69 | 0.49 | 0.38 | 24 |
| ptq1 | 4.76 | 2.95 | 1.85 | 1.51 | 1.03 | 0.79 | 0.55 | 0.44 | 32 |
| q4_k | 0.64 | 0.47 | 0.38 | 0.36 | 0.34 | 0.32 | 0.29 | 0.28 | 12 |
| q5_k | 0.63 | 0.47 | 0.37 | 0.34 | 0.32 | 0.29 | 0.27 | 0.26 | 12 |
| q6_k | 0.48 | 0.40 | 0.31 | 0.30 | 0.30 | 0.27 | 0.26 | 0.24 | 12 |

Neoverse N2 (`I8MM_GROUP_MIN_TOKENS`):

| type | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | threshold |
|---|---|---|---|---|---|---|---|---|---|
| q8_0 | 1.01 | 0.71 | 0.56 | 0.51 | 0.44 | 0.40 | 0.37 | 0.35 | 12 |
| q1_0 | 0.82 | 0.65 | 0.49 | 0.46 | 0.42 | 0.38 | 0.34 | 0.32 | 12 |
| pq2 | 2.25 | 1.46 | 1.01 | 0.89 | 0.65 | 0.54 | 0.49 | 0.43 | 16 |
| ptq1 | 5.42 | 3.66 | 2.32 | 1.96 | 1.44 | 1.15 | 0.81 | 0.68 | 48 |
| q4_k | 1.28 | 0.80 | 0.63 | 0.55 | 0.48 | 0.43 | 0.38 | 0.36 | 12 |
| q5_k | 1.09 | 0.66 | 0.53 | 0.46 | 0.40 | 0.35 | 0.32 | 0.30 | 12 |
| q6_k | 0.93 | 0.58 | 0.47 | 0.40 | 0.35 | 0.31 | 0.28 | 0.27 | 12 |

## Attention units (`simd::prefill::AttnRows::min_rows`, `attention_blocks::KEY_BLOCK`)

ns per (query, key) of 128 floats, scoring and accumulating, one thread, run 51753927464.
"Per pair" is one `dot_f32` and one `axpy` per pair, the loop before.

| CPU | rows | keys | per pair | key block 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| EPYC 9V45 | 2 | 512 | 14.6 | 9.7 | 9.6 | 9.8 | 9.4 | 9.5 |
| | 4 | 512 | 13.8 | 8.0 | 7.9 | 8.0 | 7.6 | 7.5 |
| | 8 | 512 | 12.7 | 4.4 | 4.2 | 3.9 | 4.0 | 3.8 |
| | 32 | 512 | 12.3 | 4.8 | 4.5 | 4.5 | 4.5 | 4.3 |
| | 8 | 2048 | 14.1 | 4.6 | 4.3 | 4.4 | 4.2 | 4.2 |
| | 32 | 2048 | 12.6 | 8.2 | 8.1 | 7.9 | 7.8 | 7.8 |
| Neoverse N2 | 2 | 512 | 38.1 | 30.6 | 30.4 | 30.3 | 30.3 | 30.3 |
| | 4 | 512 | 35.9 | 22.3 | 22.2 | 22.1 | 22.1 | 22.1 |
| | 8 | 512 | 35.3 | 21.2 | 21.1 | 21.0 | 21.6 | 21.6 |
| | 32 | 512 | 34.9 | 21.8 | 21.6 | 21.6 | 21.5 | 21.5 |
| | 8 | 2048 | 38.1 | 23.1 | 23.2 | 23.6 | 23.9 | 23.9 |
| | 32 | 2048 | 35.2 | 22.8 | 22.6 | 22.5 | 22.5 | 22.8 |

A unit takes this path from 2 rows, a one-token step's too (its rows are the query heads per K/V
head). One-token attention with 32 query heads of 128 on an F32 cache, µs, median (min-max) of 7
interleaved rounds, 4 threads, run 51759116307; one attention call, not a model:

| CPU | rows | keys | per pair | here |
|---|---|---|---|---|
| Xeon 6975P-C | 4 | 512 | 273 (271-276) | 164 (162-165) |
| | 4 | 4096 | 1964 (1892-1986) | 1099 (1085-1456) |
| | 2 | 512 | 399 (394-406) | 254 (252-257) |
| | 2 | 4096 | 2614 (2578-2664) | 1734 (1681-1804) |
| | 1 | 512 | 468 (465-474) | 398 (394-402) |
| | 1 | 4096 | 4612 (4525-4799) | 3787 (3691-4173) |
| Neoverse N2 | 4 | 512 | 239 (235-252) | 126 (124-130) |
| | 4 | 4096 | 2086 (1928-2184) | 1048 (1033-1099) |
| | 2 | 512 | 300 (296-304) | 259 (251-268) |
| | 2 | 4096 | 2726 (2523-2911) | 2397 (2253-2788) |
| | 1 | 512 | 417 (402-435) | 335 (323-347) |
| | 1 | 4096 | 3913 (3433-4155) | 4078 (3914-4708) |

One row stays on the per-pair loop: at 4096 keys its ranges overlap on N2, and on the Xeon with 2
threads. Prefetching the V rows here as well changed nothing (run 51757400655). The minimum is a
field of each level's table: 2 for AVX-512 VNNI and for NEON with `i8mm`, the two levels timed.
NEON without `i8mm` was not timed and keeps the per-pair loop.

### The same run on F16 and Q8_0 caches: slower and faster cells

The F32 cache is the default. F16 and Q8_0 are opt-in (`BFI_KV_TYPE`, or the engine's `kvDtype`),
so only a user who chose one reaches the cells below. The run also timed those caches at 1 and 2
tokens. These cells have separate ranges (µs, median (min-max) of 7 rounds, "from 2 rows" is the
build whose minimum is 2):

| CPU | threads | cache | tokens | keys | K/V heads | per-pair build | from 2 rows |
|---|---|---|---|---|---|---|---|
| Xeon 6975P-C | 2 | F16 | 1 | 4096 | 8 | 13322 (13214-13387) | 16713 (16645-16783) |
| Xeon 6975P-C | 4 | Q8_0 | 2 | 512 | 16 | 601 (597-607) | 708 (680-737) |
| Neoverse N2 | 4 | Q8_0 | 2 | 512 | 16 | 544 (539-546) | 750 (730-753) |
| Xeon 6975P-C | 4 | Q8_0 | 2 | 512 | 8 | 520 (514-526) | 470 (460-475) |
| Neoverse N2 | 4 | Q8_0 | 2 | 512 | 8 | 566 (557-580) | 449 (447-450) |

They are the clearest of each kind, not all: with 2 threads the Xeon's F16 cells are 20 to 28 %
slower at every size timed. **None of them, slower or faster, is an effect of the several-rows
kernels**: by the source, a step of at most 16 tokens reads F16 and Q8_0 rows as they are stored,
and such a unit runs the per-pair loop in every build. The build whose minimum is 1 row took 12703
(12665-12719) in the first cell, less than the per-pair one. What does differ between the builds
there is not known.

Timed again in run 51780654912 (Xeon 8573C and Xeon 6975P-C, 8 rounds, builds alternated; "per
pair" is the same source with the several-rows kernels never taken). µs on the 6975P-C:

| cell | process | per pair | from 2 rows |
|---|---|---|---|
| F16, 2 threads, 1 token, 4096 keys, 8 K/V heads | its own | 13223 (13173-13308) | 13225 (13148-13304) |
| F16, 2 threads, 1 token, 512 keys, 8 K/V heads | its own | 1669 (1662-1677) | 1668 (1652-1673) |
| Q8_0, 4 threads, 2 tokens, 512 keys, 16 K/V heads | its own | 736 (717-790) | 733 (715-782) |
| the same | after F32 and F16 cells | 611 (602-625) | 713 (672-724) |
| Q8_0, 4 threads, 2 tokens, 512 keys, 8 K/V heads | its own | 531 (522-556) | 524 (511-537) |
| the same | after F32 and F16 cells | 523 (517-527) | 462 (452-529) |

**A reading depends on which cells ran earlier in the same process.** In a process of its own, each
cell takes the same time in both builds, on both Xeons. The cause of the dependence is unknown, and so
is whether it explains the F16 cells of the first table, which were not timed again after other cells
at 2 threads. Timings after this run use one process per cell.

## KV store tasks (`kv::STORE_TOKENS`)

µs to store 512 tokens of 4 heads × 128 floats, all of the runner's threads, by tokens per task,
run 51753927464:

| CPU | cache | 8 | 16 | 32 | 64 | 128 | 512 (one task) |
|---|---|---|---|---|---|---|---|
| EPYC 9V45 | F32 | 16.1 | 15.5 | 14.6 | 14.0 | 13.7 | 16.5 |
| | F16 | 130.4 | 130.8 | 130.6 | 130.9 | 130.0 | 312.7 |
| | Q8_0 | 39.9 | 39.4 | 38.9 | 38.3 | 37.8 | 80.2 |
| Neoverse N2 | F32 | 21.3 | 21.1 | 20.4 | 20.2 | 17.7 | 37.9 |
| | F16 | 70.3 | 68.8 | 67.1 | 66.3 | 65.0 | 226.7 |
| | Q8_0 | 45.3 | 44.5 | 43.0 | 43.2 | 41.7 | 134.9 |

For 512 tokens the size hardly matters once the work is split; 128 is the fastest by up to 7 % (F32
on N2: 13 %). 32 is kept because it also splits a prompt of 64 tokens; such a prompt was not timed.

Unexplained: two runs on EPYC 7763 timed the F32 store at 207-210 µs at every task size, while the
one-task store took 28 µs: 51754450269 (commit c2ea758) and 51760037397 (commit b6816c8). Both
builds held AVX2 kernels that are not on this branch; the other build in the second run, without
them, took 25 µs for the same store loop. A third run (51762387542) with those kernels and an F32
copy one row at a time took 25 µs. The cause is not known. The row-at-a-time copy was slower on a Xeon
Platinum 8573C (28.4 to 32.1 and 29.3 to 33.6 µs in two runs) and no faster on a Xeon 6975P-C or a
Neoverse N2, so F32 rows are stored with one copy a task. When new AVX2 kernels land, the F32 store is
to be timed again on an EPYC 7763.

### F16 rows, converted with vector instructions

F16 rows were converted one value per call. They now take `fcvtl` / `fcvtn` on aarch64 (base NEON, so
cores without `FEAT_FP16` too) and F16C on x86. Medians (min-max) of 7 rounds (the store) and 5 (the
attention), run 51762912210, commits c3c11f1 and 71fe81d, 4 threads. At 71fe81d both architectures
converted through the `half` crate, whose vector path on arm64 needs `FEAT_FP16`; the N2 has it.

| CPU | what, F16 cache | one value per call | vectors |
|---|---|---|---|
| EPYC 9V45 | one-token attention, 32 heads / 8 K/V heads, 512 keys, µs | 1336 (1266-1383) | 175 (174-178) |
| | the same, 4096 keys | 10062 (10021-10927) | 1498 (1476-1515) |
| | store 512 tokens, 32 a task, µs | 142.2 (139.8-178.9) | 32.9 (31.6-37.8) |
| Neoverse N2 | one-token attention, 512 keys, µs | 1043 (1040-1046) | 280.7 (276-284) |
| | the same, 4096 keys | 8292 (8272-8304) | 2149 (2138-2205) |
| | store 512 tokens, 32 a task, µs | 64.6 (64.2-65.3) | 32.2 (31.3-32.7) |

The code as it is now (`fcvtl` / `fcvtn` on arm64), run 51771713990, commits 9891cc1 and aef785a, the
same cells, four jobs:

| CPU | what, F16 cache | one value per call | vectors |
|---|---|---|---|
| Xeon 6975P-C | attention, 512 keys, µs | 1559 (1555-1575) | 322 (312-331) |
| | 4096 keys | 12593 (12525-13215) | 2468 (2445-3198) |
| | store, µs | 117.2 (116.9-117.9) | 34.7 (34.2-35.3) |
| EPYC 7763 (AVX2) | attention, 512 keys, µs | 2524 (2520-2526) | 393 (392-395) |
| | 4096 keys | 20348 (20333-20400) | 3169 (3161-3182) |
| | store, µs | 211.4 (210.2-212.8) | 51.6 (51.2-51.8) |
| Neoverse N2 | attention, 512 keys, µs | 1074 (1072-1077) | 281 (273-284) |
| | 4096 keys | 8505 (8478-8527) | 2184 (2135-2212) |
| | store, µs | 75.0 (73.7-76.7) | 31.8 (30.1-32.8) |
| Neoverse N2, another job | attention, 512 keys, µs | 1069 (1062-1092) | 250 (249-268) |
| | 4096 keys | 8493 (8484-8523) | 1868 (1835-1893) |
| | store, µs | 72.3 (71.7-73.8) | 27.6 (27.0-36.8) |

No core without `FEAT_FP16` was timed: GitHub's arm64 runners all have it.

Both runs above timed all their cells in one process, where a reading depends on the cells before it
(see the F16 and Q8_0 section). With each cell in a process of its own, run 51780654912, commits 78f5592
and aef785a, 2 threads, 8 K/V heads, 8 rounds, one-token attention in µs:

| CPU | keys | one value per call | vectors |
|---|---|---|---|
| Xeon 6975P-C | 512 | 1668 (1652-1673) | 401 (394-409) |
| | 4096 | 13225 (13148-13304) | 3103 (2892-3144) |
| Xeon 8573C | 512 | 1797 (1788-1807) | 419 (409-430) |
| | 4096 | 14166 (14045-14557) | 3462 (3436-3518) |

The store was not timed that way.

Whole model: Qwen3-0.6B, `bfi bench`, main da0ee0b against 2e19884, 8 rounds, builds alternated,
median tok/s (min-max), one thread per core. Decode of 128 tokens:

| CPU, run | cache | Q4_K_M main | Q4_K_M vectors | Q8_0 main | Q8_0 vectors |
|---|---|---|---|---|---|
| Xeon 6973P-C, 51837552899 | F16 | 40.2 (39.2-40.8) | 47.9 (43.9-47.9) | 28.9 (28.1-29.6) | 32.9 (32.2-33.9) |
| | F32 | 51.2 (50.5-51.4) | 51.0 (46.7-51.4) | 33.9 (33.2-34.2) | 33.9 (33.3-34.6) |
| EPYC 9V74, 51791113181 | F16 | 43.0 (41.7-44.2) | 59.6 (59.3-60.0) | 37.5 (36.9-38.6) | 49.8 (48.6-49.9) |
| | F32 | 62.1 (59.6-62.7) | 62.0 (61.0-62.6) | 52.1 (51.7-52.4) | 52.0 (51.1-52.5) |
| EPYC 9V74, another VM, same run | F16 | 34.4 (32.9-35.0) | 47.7 (46.2-48.2) | 32.4 (32.0-33.4) | 45.3 (44.5-45.9) |
| | F32 | 49.7 (49.5-50.1) | 49.3 (48.3-49.9) | 47.4 (47.0-47.6) | 47.3 (46.6-47.7) |
| Neoverse V3, 51793016390 | F16 | 66.9 (63.0-67.3) | 80.3 (76.5-81.4) | 81.0 (77.6-83.6) | 100.9 (98.5-103.3) |
| | F32 | 79.3 (78.4-81.0) | 79.5 (77.4-80.4) | 99.9 (96.7-101.7) | 100.0 (96.9-103.6) |

With an F16 cache decode is 14 to 40 % faster, ranges separate on every host. With the F32
cache, the default, all ranges overlap. On the Xeon, whose ranges are wide, a 512-token prompt overlaps for both caches:
F16 462 (409-466) to 479 (388-485) for Q4_K_M and 515 (434-521) to 541 (456-546) for Q8_0. The second
9V74 VM ran prompts at half the speed of the first; its CPU flags were not recorded.
