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

| Model | Before | Selector | Kernels | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 62.59 (59.63–63.03) | 62.74 (61.22–64.66) | 73.02 (72.43–73.40) | 81.14 (80.19–81.62) | 62.30 (60.53–62.53) |
| Qwen3-0.6B-Q8_0 | 70.77 (70.32–71.46) | 70.90 (70.18–71.95) | 70.59 (69.42–72.29) | 83.10 (81.25–85.24) | 81.26 (80.30–81.55) |
| Bonsai-1.7B-Q1_0 | 41.87 (41.63–42.08) | 44.30 (43.95–44.61) | 44.02 (43.87–44.32) | 34.59 (32.79–34.86) | 31.87 (31.69–32.02) |
| Qwen3-0.6B-Q5_K_M | 53.27 (52.92–54.35) | 54.33 (54.25–54.35) | 62.24 (61.98–62.35) | 59.76 (59.51–59.91) | 52.10 (51.93–52.74) |
| Qwen3-1.7B-Q4_K_M | 25.06 (24.83–25.15) | 26.11 (25.90–26.15) | 29.90 (29.14–30.22) | 34.34 (34.19–34.48) | 24.35 (24.27–24.41) |
| Qwen3-4B-Q4_K_M | 11.36 (11.36–11.38) | 11.23 (11.23–11.31) | 13.67 (13.62–13.72) | 16.23 (16.17–16.47) | 10.89 (10.78–10.92) |

## Neoverse-V3, 4 threads

| Model | Before | Selector | Kernels | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 68.43 (67.69–70.29) | 77.06 (75.71–79.19) | 87.13 (77.14–87.32) | 82.36 (80.17–84.16) | 62.32 (61.43–63.48) |
| Qwen3-0.6B-Q8_0 | 82.56 (81.69–83.74) | 92.85 (85.34–94.12) | 91.48 (89.23–96.55) | 85.86 (82.73–88.16) | 85.76 (63.01–95.01) |
| Bonsai-1.7B-Q1_0 | 44.53 (44.31–44.57) | 44.79 (44.71–45.22) | 44.78 (44.42–45.17) | 34.89 (33.67–35.06) | 30.08 (29.87–30.18) |
| Qwen3-0.6B-Q5_K_M | 57.59 (51.98–59.08) | 63.19 (61.14–64.49) | 71.47 (70.32–72.12) | 60.91 (59.60–62.22) | 50.60 (48.58–51.55) |
| Qwen3-1.7B-Q4_K_M | 26.21 (25.33–26.91) | 29.30 (28.91–29.72) | 32.54 (32.20–32.63) | 33.39 (32.31–33.41) | 24.00 (23.73–25.14) |
| Qwen3-4B-Q4_K_M | 12.03 (11.27–12.23) | 12.76 (12.76–12.76) | 14.83 (14.57–14.84) | 15.27 (15.27–15.61) | 11.44 (11.09–11.75) |

## Intel(R) Xeon(R) 6975P-C, 2 threads

| Model | Before | Selector | Kernels | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 37.69 (37.32–37.98) | 48.01 (47.27–48.40) | 54.50 (53.27–56.69) | 39.24 (38.46–39.88) | 26.75 (26.61–27.45) |
| Qwen3-0.6B-Q8_0 | 29.53 (28.87–30.12) | 32.80 (32.16–33.07) | 41.15 (39.35–41.39) | 44.89 (43.53–46.60) | 34.73 (33.77–35.53) |
| Bonsai-1.7B-Q1_0 | 34.93 (33.37–35.08) | 46.52 (44.72–47.38) | 46.61 (45.63–47.74) | 19.65 (19.22–19.95) | 17.87 (17.53–18.16) |
| Qwen3-0.6B-Q5_K_M | 35.43 (35.06–35.59) | 44.83 (44.34–45.22) | 51.56 (50.33–51.68) | 29.78 (29.24–29.97) | 25.91 (25.30–26.81) |
| Qwen3-1.7B-Q4_K_M | 15.82 (15.70–16.01) | 19.10 (18.99–19.22) | 21.07 (20.89–21.15) | 16.43 (16.26–16.49) | 10.71 (10.60–10.85) |
| Qwen3-4B-Q4_K_M | 7.23 (7.12–7.25) | 8.21 (8.21–8.22) | 8.94 (8.90–8.94) | 7.92 (7.89–7.93) | 4.99 (4.99–5.01) |

## INTEL(R) XEON(R) PLATINUM 8573C, 2 threads

| Model | Before | Selector | Kernels | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 34.12 (33.34–34.52) | 48.37 (47.90–48.90) | 54.24 (53.33–54.74) | 42.97 (42.62–43.11) | 38.21 (37.49–38.53) |
| Qwen3-0.6B-Q8_0 | 31.78 (30.87–32.14) | 41.98 (41.74–43.14) | 37.53 (36.45–38.01) | 49.54 (47.69–50.40) | 27.70 (26.99–28.22) |
| Bonsai-1.7B-Q1_0 | 33.43 (32.55–35.23) | 42.52 (41.35–43.69) | 42.59 (42.07–42.83) | 29.60 (29.44–29.76) | 34.72 (34.33–35.43) |
| Qwen3-0.6B-Q5_K_M | 30.41 (29.02–31.17) | 43.79 (43.49–43.94) | 48.41 (48.25–49.28) | 33.57 (33.31–34.10) | 33.51 (33.21–33.56) |
| Qwen3-1.7B-Q4_K_M | 12.14 (12.07–12.14) | 16.73 (16.66–16.77) | 18.73 (18.68–18.82) | 15.17 (15.16–15.21) | 13.71 (13.70–13.80) |
| Qwen3-4B-Q4_K_M | 5.35 (5.31–5.41) | 6.99 (6.92–7.07) | 7.65 (7.64–7.66) | 6.89 (6.88–6.92) | 6.04 (5.93–6.05) |

## What this shows

- Prefetch is faster on both Xeons for every type, and on the Neoverse-N2 only for `Q1_0` (forced steps in the same jobs). On
  the Neoverse-V3 it is faster for Qwen3-0.6B and Qwen3-1.7B; on Qwen3-4B the ranges overlap.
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
- Its cost is the time its slower candidates added: at most 12 ms on Qwen3-0.6B and Bonsai-1.7B, 23 ms on Qwen3-1.7B, 40 ms on
  Qwen3-4B, at most 0.6 token each.
- Regression: Neoverse-N2, Qwen3-4B Q4_K_M, 11.36 to 11.23 with the selector alone (about 1%, ranges apart). The same build with
  the plain tile forced and nothing timed gives 11.33 (11.31–11.33). The cause is not isolated: three rounds are too few.
- An arm64 one-row `Q8_0` tile was tried in the same run and gained nothing over the pass; it was not kept.
