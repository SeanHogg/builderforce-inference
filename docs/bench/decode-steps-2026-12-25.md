# Which decode step is fastest depends on the CPU (2026-12-25)

Run: `bench-engines.yml` run 51746051569, four VMs, every engine of a row in the same job. tg128 in tokens/s, median
(min–max); five rounds for the first three models, three for the others. Do not compare across CPUs.
The Bonsai rows are from before the rope-scaling fix: bfi ignored that model's YaRN scaling, so its output was wrong. The
kernels' work should be the same, but those rows have to be measured again.

- Before: `95b1296`. Selector: `f32d29c`, the same kernels with each region shape on the step
  `cpu::decode_pick` timed fastest. The selector was changed after this run (`facc262`: when a turn is handed out and given
  back, what counts as a sample, the key) and has not been measured since.
- **The choice rule changed too**: another step must now lead the default by 3% in the median and in the fastest sample,
  gives way under 1%, and the default is never dropped early. Every cell that ran the selector's own choice (the Selector
  and Kernels columns, "auto") is from the old rule and must be measured again before it is quoted. The forced steps are
  not affected.
- Kernels: `6527b47`, the selector with the arm64 one-row K-quant tiles, the AVX-512 VNNI K-quant row (`x86::k_row`) and the
  AVX-512 VNNI `Q8_0` stream (`x86::q8_seq`) in place of the 8-row pass.
- llama.cpp `b13628` and ik_llama.cpp `4b410dc`, built from source with the same gcc and flags.

## Neoverse-N2, 4 threads

| Model | Before the picker (95b1296) | Selector, auto (old rule) | Kernels, auto (old rule) | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 62.59 (59.63–63.03) | 62.74 (61.22–64.66) | 73.02 (72.43–73.40) | 81.14 (80.19–81.62) | 62.30 (60.53–62.53) |
| Qwen3-0.6B-Q8_0 | 70.77 (70.32–71.46) | 70.90 (70.18–71.95) | 70.59 (69.42–72.29) | 83.10 (81.25–85.24) | 81.26 (80.30–81.55) |
| Bonsai-1.7B-Q1_0 | 41.87 (41.63–42.08) | 44.30 (43.95–44.61) | 44.02 (43.87–44.32) | 34.59 (32.79–34.86) | 31.87 (31.69–32.02) |
| Qwen3-0.6B-Q5_K_M | 53.27 (52.92–54.35) | 54.33 (54.25–54.35) | 62.24 (61.98–62.35) | 59.76 (59.51–59.91) | 52.10 (51.93–52.74) |
| Qwen3-1.7B-Q4_K_M | 25.06 (24.83–25.15) | 26.11 (25.90–26.15) | 29.90 (29.14–30.22) | 34.34 (34.19–34.48) | 24.35 (24.27–24.41) |
| Qwen3-4B-Q4_K_M | 11.36 (11.36–11.38) | 11.23 (11.23–11.31) | 13.67 (13.62–13.72) | 16.23 (16.17–16.47) | 10.89 (10.78–10.92) |

## Neoverse-V3, 4 threads

| Model | Before the picker (95b1296) | Selector, auto (old rule) | Kernels, auto (old rule) | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 68.43 (67.69–70.29) | 77.06 (75.71–79.19) | 87.13 (77.14–87.32) | 82.36 (80.17–84.16) | 62.32 (61.43–63.48) |
| Qwen3-0.6B-Q8_0 | 82.56 (81.69–83.74) | 92.85 (85.34–94.12) | 91.48 (89.23–96.55) | 85.86 (82.73–88.16) | 85.76 (63.01–95.01) |
| Bonsai-1.7B-Q1_0 | 44.53 (44.31–44.57) | 44.79 (44.71–45.22) | 44.78 (44.42–45.17) | 34.89 (33.67–35.06) | 30.08 (29.87–30.18) |
| Qwen3-0.6B-Q5_K_M | 57.59 (51.98–59.08) | 63.19 (61.14–64.49) | 71.47 (70.32–72.12) | 60.91 (59.60–62.22) | 50.60 (48.58–51.55) |
| Qwen3-1.7B-Q4_K_M | 26.21 (25.33–26.91) | 29.30 (28.91–29.72) | 32.54 (32.20–32.63) | 33.39 (32.31–33.41) | 24.00 (23.73–25.14) |
| Qwen3-4B-Q4_K_M | 12.03 (11.27–12.23) | 12.76 (12.76–12.76) | 14.83 (14.57–14.84) | 15.27 (15.27–15.61) | 11.44 (11.09–11.75) |

## Intel(R) Xeon(R) 6975P-C, 2 threads

| Model | Before the picker (95b1296) | Selector, auto (old rule) | Kernels, auto (old rule) | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 37.69 (37.32–37.98) | 48.01 (47.27–48.40) | 54.50 (53.27–56.69) | 39.24 (38.46–39.88) | 26.75 (26.61–27.45) |
| Qwen3-0.6B-Q8_0 | 29.53 (28.87–30.12) | 32.80 (32.16–33.07) | 41.15 (39.35–41.39) | 44.89 (43.53–46.60) | 34.73 (33.77–35.53) |
| Bonsai-1.7B-Q1_0 | 34.93 (33.37–35.08) | 46.52 (44.72–47.38) | 46.61 (45.63–47.74) | 19.65 (19.22–19.95) | 17.87 (17.53–18.16) |
| Qwen3-0.6B-Q5_K_M | 35.43 (35.06–35.59) | 44.83 (44.34–45.22) | 51.56 (50.33–51.68) | 29.78 (29.24–29.97) | 25.91 (25.30–26.81) |
| Qwen3-1.7B-Q4_K_M | 15.82 (15.70–16.01) | 19.10 (18.99–19.22) | 21.07 (20.89–21.15) | 16.43 (16.26–16.49) | 10.71 (10.60–10.85) |
| Qwen3-4B-Q4_K_M | 7.23 (7.12–7.25) | 8.21 (8.21–8.22) | 8.94 (8.90–8.94) | 7.92 (7.89–7.93) | 4.99 (4.99–5.01) |

## INTEL(R) XEON(R) PLATINUM 8573C, 2 threads

| Model | Before the picker (95b1296) | Selector, auto (old rule) | Kernels, auto (old rule) | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 34.12 (33.34–34.52) | 48.37 (47.90–48.90) | 54.24 (53.33–54.74) | 42.97 (42.62–43.11) | 38.21 (37.49–38.53) |
| Qwen3-0.6B-Q8_0 | 31.78 (30.87–32.14) | 41.98 (41.74–43.14) | 37.53 (36.45–38.01) | 49.54 (47.69–50.40) | 27.70 (26.99–28.22) |
| Bonsai-1.7B-Q1_0 | 33.43 (32.55–35.23) | 42.52 (41.35–43.69) | 42.59 (42.07–42.83) | 29.60 (29.44–29.76) | 34.72 (34.33–35.43) |
| Qwen3-0.6B-Q5_K_M | 30.41 (29.02–31.17) | 43.79 (43.49–43.94) | 48.41 (48.25–49.28) | 33.57 (33.31–34.10) | 33.51 (33.21–33.56) |
| Qwen3-1.7B-Q4_K_M | 12.14 (12.07–12.14) | 16.73 (16.66–16.77) | 18.73 (18.68–18.82) | 15.17 (15.16–15.21) | 13.71 (13.70–13.80) |
| Qwen3-4B-Q4_K_M | 5.35 (5.31–5.41) | 6.99 (6.92–7.07) | 7.65 (7.64–7.66) | 6.89 (6.88–6.92) | 6.04 (5.93–6.05) |

## The new default against main

Run 51787374347, seven VMs: main is `748cf8d`, whose picker uses the new rule; the new build is `d16d613` with its own choice. tg128 in
tokens/s, median (min–max), all engines of a row in the same job; pp512 of the two builds beside it. "Faster" is only written where
the ranges are apart.

**These speeds are from a build with three K-quant candidates in the AVX-512 VNNI table. The shipped build has four.** The fourth's
extra picking time, and any effect on the choice, is not measured.

| CPU | Model | main | New | Decode | llama.cpp | ik_llama | main pp512 | New pp512 |
|---|---|---|---|---|---|---|---|---|
| AMD EPYC 7763 | 0.6B-Q4_K_M | 45.84 (42.53–46.54) | 45.82 (44.68–46.27) | overlap | 53.28 (49.78–55.73) | 53.80 (50.77–54.39) | 184 (180–185) | 183 (178–185) |
| AMD EPYC 7763 | 0.6B-Q8_0 | 42.89 (37.75–45.10) | 44.09 (39.07–44.58) | overlap | 38.67 (36.48–39.74) | 40.25 (38.51–41.19) | 137 (133–138) | 137 (123–138) |
| AMD EPYC 7763 | 4B-Q4_K_M | 8.15 (8.09–8.23) | 8.16 (8.04–8.19) | overlap | 9.30 (9.04–9.53) | 9.48 (9.15–9.54) | 31 (31–31) | 31 (31–31) |
| AMD EPYC 9V74 | 0.6B-Q4_K_M | 59.28 (58.53–59.83) | 68.97 (65.87–70.05) | faster | 69.57 (68.11–71.10) | 65.43 (62.72–70.36) | 373 (367–380) | 376 (371–379) |
| AMD EPYC 9V74 | 0.6B-Q8_0 | 48.54 (46.06–50.77) | 49.50 (46.21–51.35) | overlap | 44.61 (41.28–45.28) | 47.44 (44.45–49.88) | 423 (415–427) | 425 (414–431) |
| AMD EPYC 9V74 | 4B-Q4_K_M | 11.26 (10.82–11.29) | 12.44 (12.13–12.47) | faster | 13.68 (13.36–13.76) | 13.12 (13.08–13.34) | 59 (59–60) | 59 (58–60) |
| Intel Xeon 6975P-C | 0.6B-Q4_K_M | 51.16 (50.13–51.70) | 57.84 (55.73–59.02) | faster | 38.61 (36.90–40.75) | 26.36 (24.74–31.08) | 431 (424–437) | 428 (421–438) |
| Intel Xeon 6975P-C | 0.6B-Q8_0 | 34.32 (33.49–36.33) | 42.06 (41.43–43.10) | faster | 46.62 (44.31–50.05) | 34.59 (33.38–35.71) | 491 (476–492) | 489 (475–493) |
| Intel Xeon 6975P-C | 4B-Q4_K_M | 8.27 (8.03–8.28) | 9.04 (8.97–9.08) | faster | 7.67 (7.47–7.76) | 4.60 (4.53–4.70) | 72 (70–72) | 72 (71–72) |
| Intel Xeon 6975P-C | 0.6B-Q4_K_M | 50.53 (48.81–52.07) | 59.00 (55.97–59.92) | faster | 39.54 (37.44–41.38) | 29.31 (27.50–30.91) | 432 (415–438) | 434 (410–440) |
| Intel Xeon 6975P-C | 0.6B-Q8_0 | 35.10 (33.60–37.28) | 42.43 (40.14–43.21) | faster | 46.49 (44.73–50.31) | 34.06 (32.21–35.66) | 491 (475–500) | 492 (482–501) |
| Intel Xeon 6975P-C | 4B-Q4_K_M | 8.21 (8.19–8.37) | 9.14 (9.05–9.21) | faster | 7.71 (7.66–7.88) | 4.71 (4.59–4.73) | 72 (71–73) | 73 (71–73) |
| Neoverse-N2 | 0.6B-Q4_K_M | 67.96 (66.78–68.91) | 76.76 (75.14–77.59) | faster | 82.38 (78.50–84.27) | 63.10 (60.96–63.65) | 426 (420–430) | 424 (405–428) |
| Neoverse-N2 | 0.6B-Q8_0 | 73.95 (71.21–74.82) | 73.15 (71.60–74.55) | overlap | 83.75 (79.89–86.99) | 82.47 (76.47–83.64) | 434 (433–439) | 436 (427–439) |
| Neoverse-N2 | 4B-Q4_K_M | 11.65 (11.61–11.67) | 13.99 (13.89–14.01) | faster | 16.14 (16.09–16.29) | 10.92 (10.54–10.98) | 68 (67–69) | 68 (67–68) |
| Neoverse-N2 | 0.6B-Q4_K_M | 67.86 (65.79–68.48) | 76.57 (73.03–77.31) | faster | 83.80 (79.17–85.54) | 62.37 (53.42–62.79) | 426 (409–430) | 426 (418–428) |
| Neoverse-N2 | 0.6B-Q8_0 | 73.89 (73.13–74.87) | 73.12 (69.67–74.40) | overlap | 83.95 (78.14–85.66) | 81.92 (80.82–83.69) | 435 (429–439) | 432 (428–436) |
| Neoverse-N2 | 4B-Q4_K_M | 11.63 (11.62–11.64) | 14.04 (13.91–14.05) | faster | 16.21 (16.18–16.28) | 10.94 (10.89–10.96) | 68 (67–69) | 68 (67–68) |
| Neoverse-V3 | 0.6B-Q4_K_M | 81.77 (78.28–81.86) | 89.73 (80.88–92.65) | overlap | 81.62 (78.95–86.80) | 63.76 (53.79–68.33) | 443 (442–446) | 439 (437–442) |
| Neoverse-V3 | 0.6B-Q8_0 | 103.29 (100.87–104.43) | 105.17 (95.21–105.82) | overlap | 91.24 (78.28–102.77) | 94.39 (85.03–106.73) | 452 (451–455) | 451 (448–454) |
| Neoverse-V3 | 4B-Q4_K_M | 12.76 (12.55–12.92) | 15.64 (14.53–15.93) | faster | 15.54 (14.42–16.71) | 11.17 (10.59–11.68) | 74 (74–75) | 75 (74–75) |

- No decode cell is slower with the ranges apart. The new build is faster on Q4_K_M on the Neoverse-N2, the EPYC 9V74 and the Xeon
  6975P-C, on Qwen3-4B on the Neoverse-V3, and on `Q8_0` only on the Xeon. Qwen3-0.6B on the Neoverse-V3 overlaps, and nothing changes on the
  EPYC 7763, which has no AVX-512 and runs main's kernels.
- pp512 on the Neoverse-V3, Qwen3-0.6B Q4_K_M: 442.64 to 439.29 (−0.8%). The same build with the tile forced gave 443.20 in that job, so
  this is read as noise.
- llama.cpp is still ahead of the new build on the Neoverse-N2 on every model, on the EPYC 9V74 on Qwen3-4B, on the EPYC 7763 on Q4_K_M,
  and on the Xeon on `Q8_0`.
- ik_llama.cpp is ahead of the new build, ranges apart, on the EPYC 7763 on Q4_K_M (both sizes), on the EPYC 9V74 on Qwen3-4B, and on
  the Neoverse-N2 on `Q8_0`.
- On the Neoverse-V3, Qwen3-0.6B Q4_K_M, the tile with prefetch forced for the whole model gives 95.31 (92.40–95.82) against the 89.73
  of the picker's own choice. The cause is not known.
- After this run the AVX-512 VNNI table got the tile with prefetch back as a fourth K-quant candidate, for the CPUs no run covered. Forced
  on main, it was behind the new build on both AVX-512 CPUs: 58.31 against 68.97 on the EPYC, 51.38 against 57.84 on the Xeon.

### What picking costs

The same run: milliseconds the slower candidates added, summed over a process (its region shapes), on a quiet machine. Mean (max) of 5
processes for main and 20 for the new build. A process decodes 256 tokens. Only part of the cost is at the start of the answer: a
shape times its candidates in its first 9 to 15 regions and then once each every 512 regions. Of the 100 ms of Qwen3-4B on
the Xeon, the output head's 33 ms are all at the start (12 to 15 regions timed). The gate and up weights cost 43 ms over 66
timed regions, at least 51 of them rechecks.

| CPU | Model | main | New, three candidates |
|---|---|---|---|
| Intel Xeon 6975P-C, machine 1 | 0.6B-Q4_K_M | 10.0 (10.6) | 27.3 (28.9) |
| Intel Xeon 6975P-C, machine 1 | 0.6B-Q8_0 | 4.8 (5.9) | 25.6 (27.1) |
| Intel Xeon 6975P-C, machine 1 | 4B-Q4_K_M | 21.8 (22.8) | 99.5 (171.7) |
| Intel Xeon 6975P-C, machine 2 | 0.6B-Q4_K_M | 8.9 (10.6) | 27.7 (30.0) |
| Intel Xeon 6975P-C, machine 2 | 0.6B-Q8_0 | 5.9 (6.7) | 26.4 (29.8) |
| Intel Xeon 6975P-C, machine 2 | 4B-Q4_K_M | 22.1 (23.8) | 100.3 (117.9) |
| AMD EPYC 9V74 | 0.6B-Q4_K_M | 1.4 (1.6) | 8.6 (12.1) |
| AMD EPYC 9V74 | 0.6B-Q8_0 | 14.3 (15.2) | 29.6 (33.0) |
| AMD EPYC 9V74 | 4B-Q4_K_M | 19.1 (21.2) | 25.8 (33.1) |
| AMD EPYC 7763 | 0.6B-Q4_K_M | 3.2 (9.2) | 1.5 (3.8) |
| AMD EPYC 7763 | 0.6B-Q8_0 | 8.3 (9.9) | 17.6 (23.5) |
| AMD EPYC 7763 | 4B-Q4_K_M | 11.4 (19.9) | 9.4 (14.4) |
| Neoverse-N2, machine 1 | 0.6B-Q4_K_M | 2.1 (3.2) | 3.4 (6.6) |
| Neoverse-N2, machine 1 | 0.6B-Q8_0 | 6.1 (7.2) | 5.9 (6.3) |
| Neoverse-N2, machine 1 | 4B-Q4_K_M | 18.5 (22.3) | 19.2 (26.9) |
| Neoverse-N2, machine 2 | 0.6B-Q4_K_M | 1.8 (2.5) | 2.9 (4.8) |
| Neoverse-N2, machine 2 | 0.6B-Q8_0 | 6.1 (6.4) | 6.0 (8.0) |
| Neoverse-N2, machine 2 | 4B-Q4_K_M | 19.1 (23.0) | 18.8 (25.2) |
| Neoverse-V3 | 0.6B-Q4_K_M | 3.7 (4.3) | 3.6 (4.4) |
| Neoverse-V3 | 0.6B-Q8_0 | 3.3 (3.5) | 4.0 (5.3) |
| Neoverse-V3 | 4B-Q4_K_M | 12.0 (19.3) | 7.9 (12.4) |

With other programs busy on the machine it is higher: on Qwen3-4B 113 and 114 ms on the two Xeons (main 37 and 32), 74 on the
EPYC 9V74 (main 33).

## The forced steps again, more rounds

Run 51766605609, the same builds' successors: `dc1833a` has no picker, `8331929` is the picker as main has it (decode kernels
unchanged since; main 748cf8d adds prompt-reading work), and the new kernels are `74d9d79` with one step forced for every type
that lists it (`BFI_DECODE_STEP`). tg128 in tokens/s, median (min–max), nine rounds on Qwen3-0.6B and seven on the larger models. In this
build the AVX-512 VNNI table's tile was the zmm row. `74d9d79` ran its own choice too, under the old rule: not shown. No sample
near the 77.14 below came back in nine rounds of that cell.

### Neoverse-N2, 4 threads

| Model | Before the picker (dc1833a) | Main's picker, auto, old rule (8331929) | New kernels: tile | Tile, prefetch | Pass, prefetch | Stream, prefetch | llama.cpp | ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 60.69 (57.86–64.01) | 62.76 (59.95–65.99) | 70.30 (65.40–74.58) | 67.42 (65.83–70.14) | — | — | 74.97 (73.60–82.41) | 60.44 (58.06–62.78) |
| Qwen3-0.6B-Q8_0 | 67.47 (64.33–71.36) | 67.05 (64.19–70.96) | — | — | 50.22 (47.73–51.81) | — | 77.39 (70.35–85.00) | 72.54 (52.61–79.71) |
| Qwen3-1.7B-Q4_K_M | 25.68 (24.56–25.77) | 26.42 (25.17–26.58) | 30.70 (28.60–30.80) | not run | — | — | 35.29 (31.83–35.60) | 24.65 (23.56–24.90) |
| Qwen3-4B-Q4_K_M | 11.56 (11.12–11.60) | 11.52 (10.89–11.61) | 14.04 (13.32–14.07) | not run | — | — | 16.60 (15.49–16.75) | 11.11 (10.68–11.21) |

### Neoverse-V3, 4 threads

| Model | Before the picker (dc1833a) | Main's picker, auto, old rule (8331929) | New kernels: tile | Tile, prefetch | Pass, prefetch | Stream, prefetch | llama.cpp | ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 71.19 (69.49–71.50) | 80.37 (76.91–80.63) | 82.19 (81.52–83.49) | 93.43 (93.10–93.65) | — | — | 90.35 (88.72–92.31) | 68.91 (57.46–69.83) |
| Qwen3-0.6B-Q8_0 | 88.54 (88.21–88.90) | 100.80 (100.64–101.33) | — | — | 100.95 (100.52–101.69) | — | 96.77 (92.08–106.89) | 103.83 (96.35–109.12) |
| Qwen3-1.7B-Q4_K_M | 26.66 (26.39–26.99) | 30.01 (29.97–30.16) | 31.73 (31.45–32.50) | not run | — | — | 36.93 (35.87–37.16) | 26.25 (25.32–27.12) |
| Qwen3-4B-Q4_K_M | 12.00 (11.85–12.13) | 12.94 (12.87–13.08) | 14.47 (14.26–14.62) | not run | — | — | 16.86 (16.71–17.07) | 11.90 (11.79–12.50) |

### Intel(R) Xeon(R) 6975P-C, 2 threads, machine 1

| Model | Before the picker (dc1833a) | Main's picker, auto, old rule (8331929) | New kernels: tile | Tile, prefetch | Pass, prefetch | Stream, prefetch | llama.cpp | ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 38.08 (37.81–38.21) | 51.08 (50.81–51.24) | 32.28 (30.82–33.91) | 56.82 (56.12–57.29) | — | — | 41.44 (40.90–42.53) | 33.71 (30.21–35.51) |
| Qwen3-0.6B-Q8_0 | 30.84 (30.08–31.06) | 37.46 (34.17–38.32) | — | — | 36.25 (35.21–36.44) | 41.88 (41.24–41.94) | 51.40 (49.36–51.82) | 35.79 (34.94–36.15) |
| Qwen3-1.7B-Q4_K_M | 15.31 (15.19–15.50) | 19.51 (19.32–19.60) | 10.70 (10.69–11.53) | not run | — | — | 16.50 (16.32–16.66) | 10.53 (10.49–10.57) |
| Qwen3-4B-Q4_K_M | 6.94 (6.91–7.02) | 8.38 (8.35–8.43) | 4.65 (4.64–4.67) | not run | — | — | 7.89 (7.86–7.92) | 4.77 (4.73–4.80) |

### Intel(R) Xeon(R) 6975P-C, 2 threads, machine 2

| Model | Before the picker (dc1833a) | Main's picker, auto, old rule (8331929) | New kernels: tile | Tile, prefetch | Pass, prefetch | Stream, prefetch | llama.cpp | ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 37.28 (36.41–38.88) | 48.84 (46.81–50.80) | 30.49 (29.62–31.24) | 56.46 (53.27–57.24) | — | — | 39.74 (36.71–41.45) | 26.93 (26.10–27.77) |
| Qwen3-0.6B-Q8_0 | 29.97 (29.13–30.67) | 33.42 (32.73–34.68) | — | — | 33.46 (32.28–34.33) | 41.47 (39.05–42.58) | 46.51 (44.32–48.75) | 35.22 (34.35–36.65) |
| Qwen3-1.7B-Q4_K_M | 15.64 (15.07–15.99) | 18.87 (18.59–19.32) | 10.99 (10.84–11.42) | not run | — | — | 16.36 (15.70–16.92) | 10.79 (10.69–10.89) |
| Qwen3-4B-Q4_K_M | 7.08 (6.99–7.23) | 8.16 (8.11–8.27) | 4.72 (4.67–4.80) | not run | — | — | 7.96 (7.81–8.09) | 4.82 (4.78–5.01) |

A dash is a step the model's main weight type does not list.

- On the Xeon 6975P-C the zmm K-quant row without prefetch is slower than the AVX2 tile it had replaced: 15 to 18% on
  Qwen3-0.6B, 30% on 1.7B, 33% on 4B. With prefetch it is about 50% faster (0.6B). One thread over 256 MB of
  Q4_K rows reads 6.5–8.0 GB/s with it without prefetch, 10–11 with the AVX2 tile and about 13.5 with either prefetched; in cache the two
  are equal (15.5 and 16.0). So the loss is in fetching from memory, not in the arithmetic. That table now starts on the AVX2 tile and
  times the zmm row, with and without prefetch, against it.
- On the Neoverse cores the new tile without prefetch is faster than `dc1833a`'s on every Q4_K_M model, ranges apart.
- Neoverse-N2, Qwen3-4B Q4_K_M, the build with the selector and the old tiles (`8331929`): tile 11.57 (11.14–11.62) against 11.56
  (11.12–11.60) before, so the 1% regression below did not come back; prefetch costs it 20% (9.29).
- A CPU with AVX-VNNI and no AVX-512 (desktop CPUs) runs its own table. CI checks its results on an emulated one; its speed is
  unmeasured.

## What the first run shows

- Prefetch is faster on both Xeons for every model, and on the Neoverse-N2 only for Bonsai's `Q1_0`
  (before the rope-scaling fix, to be measured again). On the Neoverse-V3 it is faster for
  Qwen3-0.6B Q4_K_M and `Q8_0`, and Qwen3-1.7B Q4_K_M; on Qwen3-0.6B Q5_K_M and Qwen3-4B the ranges overlap.
  Run 51746051569, the selector build with one step forced for the whole model, without → with prefetch (the tile for K-quants, the
  8-row pass for `Q8_0` and `Q1_0`):

  | Model | Neoverse-N2 | Neoverse-V3 | Xeon 6975P-C | Xeon Platinum 8573C |
  |---|---|---|---|---|
  | Qwen3-0.6B-Q4_K_M | 61.95 (61.91–62.25) → 62.28 (60.42–62.46) | 67.84 (67.02–69.89) → 78.44 (75.81–79.10) | 37.29 (36.96–38.23) → 48.72 (48.50–49.51) | 33.83 (33.29–34.33) → 48.78 (48.24–49.73) |
  | Qwen3-0.6B-Q5_K_M | 54.27 (53.82–54.75) → 50.63 (50.13–51.19) | 57.21 (56.54–58.97) → 64.39 (58.37–64.65) | 35.28 (34.81–35.40) → 44.69 (42.63–45.51) | 30.75 (30.20–30.90) → 43.77 (43.17–43.98) |
  | Qwen3-0.6B-Q8_0 | 70.68 (70.23–71.19) → 52.48 (51.28–52.70) | 82.89 (81.49–84.62) → 92.66 (90.67–95.60) | 29.22 (28.67–30.02) → 32.65 (32.09–33.56) | 31.51 (30.86–32.29) → 42.29 (41.45–42.81) |
  | Bonsai-1.7B-Q1_0, before the rope-scaling fix | 41.76 (41.71–42.31) → 44.33 (44.22–44.61) | 44.46 (44.26–44.97) → 45.23 (45.07–45.35) | 34.71 (34.37–35.52) → 47.09 (46.08–47.56) | 33.38 (32.12–34.36) → 42.51 (41.28–42.74) |
  | Qwen3-1.7B-Q4_K_M | 25.13 (24.99–25.19) → 23.06 (23.04–23.22) | 26.06 (25.25–27.10) → 28.53 (28.50–28.72) | 15.85 (15.43–15.91) → 18.71 (18.60–18.93) | 12.02 (11.90–12.12) → 16.72 (16.00–16.92) |
  | Qwen3-4B-Q4_K_M | 11.33 (11.31–11.33) → 9.33 (9.32–9.33) | 12.02 (11.87–12.26) → 12.41 (12.22–12.41) | 7.16 (7.14–7.23) → 7.95 (7.94–8.00) | 5.37 (5.35–5.39) → 6.99 (6.99–7.05) |

- On the Neoverse-N2 the plain tile against the tile with prefetch, Q4_K_M:

  | Model | Build | Tile | Tile with prefetch |
  |---|---|---|---|
  | Qwen3-0.6B | Selector | 61.95 (61.91–62.25) | 62.28 (60.42–62.46) |
  | Qwen3-0.6B | Kernels | 72.85 (72.28–73.05) | 67.07 (66.74–68.36) |
  | Qwen3-1.7B | Selector | 25.13 (24.99–25.19) | 23.06 (23.04–23.22) |
  | Qwen3-4B | Selector | 11.33 (11.31–11.33) | 9.33 (9.32–9.33) |

- One Neoverse-V3 sample of Qwen3-0.6B Q4_K_M with the new kernels is low: 77.14, 87.13, 80.36, 87.21, 87.32. In the
  77.14 run the selector had made the same choices as in two of the three 87 runs, and the second decode of the same process gave 89.35
  (89.13, 90.26 and 88.79 in the 87 runs); the machine's other load during it was 5.2%. In the 80.36 run the output head
  stayed on the plain tile, whose median was 1% above the prefetched tile's there and 11 to 13% above it in the other runs.
- The `Q8_0` stream beats the 8-row pass on the Xeon 6975P-C and loses to it on the Xeon Platinum 8573C, though both run
  the AVX-512 VNNI table. So the table lists both, and the selector times them.
- The selector against the best single step forced for the whole model (same build, 24 cases): within spread in 18, faster in
  5 (it mixes steps by shape), slower in 1 (6975P-C, Qwen3-0.6B Q4_K_M, −1.5%).
- Its cost is the time its slower candidates added, in this first run (newer figures: "What picking
  costs" above): at most 12 ms on Qwen3-0.6B and Bonsai-1.7B, 23 ms on Qwen3-1.7B, 40 ms on
  Qwen3-4B, at most 0.6 token each.
- Regression: Neoverse-N2, Qwen3-4B Q4_K_M, 11.36 to 11.23 with the selector alone (about 1%, ranges apart). The same build with
  the plain tile forced and nothing timed gives 11.33 (11.31–11.33). The cause is not isolated: three rounds are too few.
- An arm64 one-row `Q8_0` tile was tried in the same run and gained nothing over the pass; it was not kept.
