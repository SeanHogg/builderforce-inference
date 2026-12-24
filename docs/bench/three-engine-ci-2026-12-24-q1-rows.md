# Three-engine CI bench — Q1_0 decode-rows kernel (2026-12-24)

## Update: run 51675465602 — multi-row decode for Q8_0, x64 Q1_0 fixes

- bfi_a = `828b96e`; bfi_b = `f380296`.
- ik_llama now runs on arm64, after the switch to static source builds.
- Verdicts use the same bar as below.

### arm64: Neoverse-N2, 4 threads, tg128 tokens/s

| Model | bfi_a | bfi_b | llama.cpp prebuilt | llama.cpp source | ik_llama | verdict for bfi_b |
|---|---|---|---|---|---|---|
| Bonsai-1.7B Q1_0 | 35.94 | **42.40 (42.12–42.59)** | 35.30 (34.70–35.42) | 34.49 | 31.76 (31.57–31.88) | **faster than all three**: 1.20× prebuilt, 1.23× source, 1.34× ik_llama |
| Qwen3-0.6B Q8_0 | 54.16 | 68.27 (67.96–71.02) | 86.34 | 84.20 | 81.06 | 1.26× bfi_a; still slower, 0.79× prebuilt |
| Qwen3-0.6B Q4_K_M | 63.48 | 63.49 | 82.97 | 81.88 | 62.42 (46.17–63.75) | within spread of ik_llama; slower than llama.cpp, 0.77× |

On arm64 prefill, ik_llama leads: Q4_K_M 297, Q8_0 322. bfi is at 172 and 226, which is still ahead of llama.cpp's 145 and 169.
For Bonsai, bfi's 98.8 beats ik_llama's 78.3.

### x64: 2 threads, a slow and noisy VM (Q4_K_M tg about half the previous run's)

| Model | bfi_a | bfi_b | llama.cpp prebuilt | ik_llama | verdict for bfi_b |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 17.74 | 25.89 (25.67–27.70) | 42.69 | 24.95 | 1.46× bfi_a; within spread of ik_llama; slower than llama.cpp |
| Bonsai-1.7B Q1_0 | 22.67 | 23.53 (23.28–24.85) | 24.47 (24.27–25.06) | 30.00 | within spread of llama.cpp; slower than ik_llama |
| Qwen3-0.6B Q4_K_M | 29.50 | 29.08 | 36.36 | 32.05 | slower |

On this VM, Bonsai prefill is 59.5 for bfi, against 34.4 for llama.cpp and 52.7 for ik_llama.

---

Run: `bench-engines.yml` run 51668403945. Same job, same VM and same models (SHA256 pinned) for every engine.
Five rounds; pp512 and tg128. Units are tokens/s, given as median (min–max).

- bfi_a = `73b9832`: before the Q1_0 decode-rows kernel.
- bfi_b = `828b96e`: with the Q1_0 decode-rows kernel.
- llama.cpp `b13628` is run both as the prebuilt release and as a source build. ik_llama.cpp is at `4b410dc`.
- Both source builds use the same gcc 13.3, OpenMP and cmake flags.

Verdict bar: "faster" only if min(X) > max(Y); "slower" only if max(X) < min(Y); otherwise "within spread".
The raw `results.md` and `results.json` are in the run's `engines-bench-*` artifacts.

## arm64: Neoverse-N2, 4 threads

| Model | Metric | bfi_a | bfi_b | llama.cpp prebuilt | llama.cpp source | bfi_b ÷ prebuilt | verdict |
|---|---|---|---|---|---|---|---|
| Bonsai-1.7B Q1_0 | tg128 | 18.80 (18.77–18.80) | **35.55 (35.51–35.90)** | 35.24 (34.74–35.41) | 34.22 (34.02–34.56) | 1.01× (1.04× vs source) | **faster** than both |
| Bonsai-1.7B Q1_0 | pp512 | 98.32 | 98.44 (97.18–98.74) | 100.72 (100.22–101.42) | 91.44 | 0.98× (1.08× vs source) | slower than prebuilt; faster than source |
| Qwen3-0.6B Q4_K_M | pp512 | 171.11 | **171.47 (171.15–171.89)** | 143.81 (142.35–144.04) | 137.28 | 1.19× (1.25× vs source) | **faster** |
| Qwen3-0.6B Q4_K_M | tg128 | 63.96 | 62.87 (62.47–63.51) | 82.25 (80.16–84.28) | 81.82 | 0.76× | slower |
| Qwen3-0.6B Q8_0 | pp512 | 228.33 | **228.59 (226.39–230.68)** | 169.15 (169.02–170.08) | 159.72 | 1.35× (1.43× vs source) | **faster** |
| Qwen3-0.6B Q8_0 | tg128 | 57.42 | 54.35 (54.05–54.44) | 85.34 (84.47–87.17) | 81.68 | 0.64× | slower |

On arm64, ik_llama did not run. Its cached binary could not load `libllama.so` (exit 127). The fix is to link both source builds statically; it follows this run.

## x64: AMD EPYC 9V74, 2 threads

| Model | Metric | bfi_a | bfi_b | llama.cpp prebuilt | llama.cpp source | ik_llama | bfi_b ÷ prebuilt | bfi_b ÷ ik_llama |
|---|---|---|---|---|---|---|---|---|
| Bonsai-1.7B Q1_0 | tg128 | 18.25 | 26.75 (26.33–26.81) | 31.79 | 31.64 | 44.32 | 0.84× | 0.60× |
| Bonsai-1.7B Q1_0 | pp512 | 71.89 | **72.20 (72.17–72.34)** | 45.54 | 44.77 | 76.63 | **1.59×** | 0.94× |
| Qwen3-0.6B Q4_K_M | tg128 | 60.69 | 61.53 | 74.56 | 73.95 | 73.28 | 0.83× | 0.84× |
| Qwen3-0.6B Q4_K_M | pp512 | 222.99 | 223.52 | 285.47 | 259.10 | 425.80 | 0.78× | 0.52× |
| Qwen3-0.6B Q8_0 | tg128 | 33.76 | 34.19 | 48.60 | 48.66 | 52.52 | 0.70× | 0.65× |
| Qwen3-0.6B Q8_0 | pp512 | 163.02 | 162.88 | 217.03 | 212.80 | 463.83 | 0.75× | 0.35× |

## What this run shows

- **This is the first verdict in which bfi beats llama.cpp at decode.** On arm64, Bonsai Q1_0 tg128 is faster than both the llama.cpp prebuilt (+0.9%) and the llama.cpp source build (+3.9%), with ranges that do not overlap. The Q1_0 decode-rows kernel raised bfi's own decode 1.89× on arm64 and 1.47× on x64.
- **bfi prefill beats llama.cpp on arm64** for Q4_K_M (1.19×) and Q8_0 (1.35×). On x64 it beats llama.cpp for Bonsai (1.59×).
- **Still behind:**
  - decode for Q4_K_M and Q8_0 on both arches;
  - Bonsai decode on x64;
  - every ik_llama x64 cell. ik's x64 prefill for Q4_K_M and Q8_0 is 2–3× ours.
- **A regression to investigate:** between bfi_a and bfi_b, arm64 tg128 dropped 5.3% for Q8_0 and 1.7% for Q4_K_M, with ranges that do not overlap. The 828b96e kernel adds no work for those formats, so it may be code layout or inlining in the shared tile. Check it in the next profile run.
- x64 runners differ from VM to VM: this one is an EPYC 9V74, the earlier runs were on an EPYC 7763. Compare x64 numbers only within one run.
