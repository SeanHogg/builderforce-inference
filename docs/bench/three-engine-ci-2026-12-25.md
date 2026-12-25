# Three-engine CI bench — team decode, multi-row kernels, i8mm and VNNI prefill (2026-12-25)

Run: `bench-engines.yml` run 51712101893. Within each architecture, every engine ran in the same job, on the
same VM and with the same models (SHA256 pinned). Five rounds, tokens/s, median (min–max).

- bfi_a = `f30fc38`: before this work.
- bfi_b = `b2f6327`: spin-wait worker team, multi-row decode for K-quants, i8mm Q8_0 prefill and decode (arm64), VNNI prefill and
  decode (x64), faster element-wise and attention work in prefill.
- llama.cpp `b13628` prebuilt; ik_llama.cpp `4b410dc` built from source.

Verdict bar: "faster" only if min(X) > max(Y), "slower" only if max(X) < min(Y), otherwise "within spread".
Do not compare numbers between architectures or between runs: the VMs differ.

## arm64: Neoverse-N2, 4 threads

| Model | Metric | bfi_a | bfi_b | llama.cpp | ik_llama | bfi_b vs bfi_a | vs llama.cpp | vs ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | pp512 | 170.96 (164.91–171.59) | 174.15 (172.63–176.46) | 143.59 (141.70–144.28) | 295.59 (294.37–297.19) | faster | faster | slower |
| Qwen3-0.6B Q4_K_M | tg128 | 61.72 (59.71–62.32) | 59.50 (58.61–60.62) | 78.62 (73.64–80.75) | 62.07 (60.22–62.74) | within spread | slower | within spread |
| Qwen3-0.6B Q8_0 | pp512 | 222.16 (221.26–228.83) | 269.19 (266.26–272.39) | 169.88 (166.12–170.18) | 319.01 (317.57–321.81) | faster | faster | slower |
| Qwen3-0.6B Q8_0 | tg128 | 69.70 (66.57–71.54) | 65.02 (63.46–67.36) | 81.08 (75.36–85.32) | 76.71 (72.26–79.56) | within spread | slower | slower |
| Bonsai-1.7B Q1_0 | pp512 | 97.14 (96.76–98.55) | 130.31 (129.44–132.44) | 101.03 (100.80–101.76) | 77.61 (70.53–78.66) | faster | faster | faster |
| Bonsai-1.7B Q1_0 | tg128 | 42.35 (41.76–42.54) | 41.66 (41.05–41.90) | 35.01 (34.69–35.28) | 31.56 (31.43–31.93) | within spread | faster | faster |

## x64: Intel Xeon 6975P-C, 2 threads

| Model | Metric | bfi_a | bfi_b | llama.cpp | ik_llama | bfi_b vs bfi_a | vs llama.cpp | vs ik_llama |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | pp512 | 224.01 (223.22–227.25) | 225.30 (222.01–225.60) | 435.45 (425.21–443.76) | 490.28 (485.21–495.31) | within spread | slower | slower |
| Qwen3-0.6B Q4_K_M | tg128 | 38.08 (37.52–38.68) | 35.47 (34.43–35.83) | 39.48 (38.13–39.55) | 25.37 (24.94–27.41) | **slower** | slower | faster |
| Qwen3-0.6B Q8_0 | pp512 | 162.62 (161.65–164.13) | 220.89 (218.61–221.91) | 465.20 (461.94–470.94) | 579.28 (578.09–579.73) | faster | slower | slower |
| Qwen3-0.6B Q8_0 | tg128 | 28.35 (28.12–28.79) | 30.10 (29.24–30.21) | 47.08 (46.33–47.81) | 35.60 (34.99–35.68) | faster | slower | slower |
| Bonsai-1.7B Q1_0 | pp512 | 77.50 (76.97–77.71) | 79.93 (79.49–80.53) | 46.10 (45.70–46.34) | 68.47 (68.28–68.51) | faster | faster | faster |
| Bonsai-1.7B Q1_0 | tg128 | 29.28 (28.78–29.33) | 35.05 (34.58–35.72) | 17.57 (17.43–17.69) | 17.59 (17.16–17.79) | faster | faster | faster |

## Decode kernels compared: K-quant tile, arm64 Q8_0 on `sdot`

Run: `bench-engines.yml` run 51721454556, five rounds, tg128 only. Both candidates are one commit on `fe96117`:
`04f60f6` decodes arm64 Q8_0 on `sdot` (K-quants on the 8-row pass), `c014007` decodes K-quants on their 1-row tile
(arm64 Q8_0 on `smmla`). So each row compares one change, and the faster side of each is what `6a9fa08` ships.

| CPU | Model | `04f60f6` | `c014007` | llama.cpp | ik_llama | Verdict |
|---|---|---|---|---|---|---|
| Neoverse-N2, 4 threads | Qwen3-0.6B Q4_K_M | 60.90 (60.56–61.36), pass | 64.39 (63.99–64.73), tile | 83.90 (82.87–85.22) | 63.76 (63.66–64.44) | tile faster |
| Neoverse-N2, 4 threads | Qwen3-0.6B Q8_0 | 71.76 (70.76–72.02), `sdot` | 68.87 (68.77–69.33), `smmla` | 87.38 (86.85–88.94) | 82.24 (79.58–82.88) | `sdot` faster |
| Neoverse-N2, 4 threads | Bonsai-1.7B Q1_0 | 42.21 (41.68–42.30) | 42.34 (42.00–42.39) | 35.46 (35.21–35.73) | 31.81 (31.71–32.12) | within spread |
| EPYC 9V74, 2 threads | Qwen3-0.6B Q4_K_M | 26.60 (25.42–27.08), pass | 60.21 (59.32–60.66), tile | 71.55 (70.40–72.92) | 70.99 (69.87–72.13) | tile faster |
| EPYC 9V74, 2 threads | Qwen3-0.6B Q8_0 | 30.89 (30.57–31.23) | 30.95 (30.43–31.05) | 46.85 (44.66–47.04) | 48.70 (48.57–50.80) | within spread |
| EPYC 9V74, 2 threads | Bonsai-1.7B Q1_0 | 30.60 (30.28–31.00) | 30.89 (29.88–31.22) | 31.40 (31.28–31.45) | 44.17 (44.11–44.22) | within spread |

## What this shows (run 51712101893)

- **Bonsai-1.7B Q1_0:** bfi is faster than both engines on both metrics on these two CPUs. This does not hold on AMD. On an
  EPYC 9V74 (run 51721454556, two bfi builds with the same kernels for this format) tg128 is 30.28–31.00 and 29.88–31.22,
  against llama.cpp 31.28–31.45 and ik_llama 44.11–44.22. pp512 there is 75.29 (74.27–75.37): faster than llama.cpp at 45.46
  (45.39–45.47), slower than ik_llama at 76.21 (75.99–76.30).
- **Qwen3-0.6B text generation:** llama.cpp is faster everywhere. Its lead is 1.11–1.56×.
- **Qwen3-0.6B prompt processing:** on arm64 bfi beats llama.cpp but not ik_llama. On the Xeon both are about twice as
  fast as bfi or more. This VM has AMX, which bfi
  has no kernels for. AMX was not the whole gap before this work: on an EPYC 9V74 without AMX (run 51668403945, bfi
  `828b96e`, which predates the VNNI prefill kernels) ik_llama was 1.9× faster on Q4_K_M and 2.8× on Q8_0. With the
  VNNI prefill kernels (bfi `04f60f6`, run 51721454556) the same CPU gives, as pp512 median (min–max):
  - Q4_K_M: bfi 236.28 (233.29–237.89), llama.cpp 279.86 (275.09–283.20), ik_llama 422.43 (421.61–424.12).
  - Q8_0: bfi 221.55 (219.82–222.30), llama.cpp 215.22 (212.25–215.90), ik_llama 454.76 (448.54–456.08).

  So bfi is ahead of llama.cpp on Q8_0 there, and ik_llama is still 1.8× and 2.1× faster than bfi.
- **Regression:** the new code generates Q4_K_M text about 7% slower than the old code on the Xeon. On an EPYC 9V74 the
  multi-row K-quant decode is far worse: 26.60 (25.42–27.08) with bfi `04f60f6` against 60.21 (59.32–60.66) with the 1-row
  tile of `c014007` (run 51721454556). Fixed on main in `e6e7921`, which decodes K-quants on the 1-row tile everywhere.

## Decode profile (arm64)

- Matrix products take most of a token: 13.1 of 14.4 ms for Q8_0 and 15.1 of 16.5 ms for Q4_K_M.
- An empty worker-team region costs 0.17–0.39 µs with 4 tasks and 0.7–1.0 µs with 16, about 0.14 ms per token (about 1%).

Decision: do not fuse a layer's regions into one (`team::run_staged`). It could recover at most that 1%.
