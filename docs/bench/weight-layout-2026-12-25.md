# Weights stored as groups of 16 rows (2026-12-25)

A weight's rows can be stored interleaved: 16 rows to a group, four columns of all 16 rows together (`simd::layout`). A
one-token step then reads one stream and fills a whole vector of rows per instruction. The bytes are the GGUF block's own
bits in another order, so a model takes the same memory and gives the same tokens. A weight is kept in one order only;
where the layout is on, a long prompt packs its tiles from the groups.

**It is on for the kinds of CPU below, each of which has a member that was measured to gain:** Neoverse-N2, EPYC 9V74,
Xeon 6973P-C, Xeon 6975P-C, and for Q4_K and Q6_K alone a Xeon Platinum 8573C whose VM hid AMX, a Xeon Platinum 8370C and an EPYC 7763
([AMD evidence note](weight-layout-amd-avx2-2026-12-26.md)). Every other CPU that
reports the same features stores groups unmeasured, such as an Apple chip or another Neoverse with `i8mm`, or a Zen 5
that runs at half width. A wrong choice costs speed, never output, and `BFI_WEIGHT_LAYOUT=gguf` undoes it. Below, "rows"
is the GGUF order and "layout" what the build chose by itself unless the heading says it was forced, both from the same
binary (`BFI_WEIGHT_LAYOUT=gguf` for rows) in the same job. **All speeds here, decode included, are historical:** every
measured build was older than the attention changes in `0640727` and `2764907`. Speeds are
tokens/s, median (min–max); tg128 is decode, 128 tokens; pp512 is a 512-token prompt. "Overlap" means the ranges
overlap: no claim either way. Neoverse runs use 4 threads, x64 runs 2. Do not compare across CPUs or jobs.

## Which CPUs store groups

arm64: every CPU with `dotprod` and `i8mm`. x64: by what CPUID reports (`simd/x86/grouped.rs`), never by a model name.

"Measured" below means a log of the cited run shows the bit. "Inferred" means it does not, or none is cited here: the
value is what the CPU model or the build's choice implies.

| CPU | Bits taken to be reported | Measured or inferred | Stored as | Speeds measured in |
|---|---|---|---|---|
| Neoverse-N2 | `dotprod`, `i8mm` | not CPUID (arm64) | groups | 3 machines, run 51873562723 |
| EPYC 9V74 | 256-bit data paths (8000_001A EAX 6) | width measured (51873562723) | groups | 3 machines, run 51873562723; 1 in 51854093930 |
| Xeon 6973P-C | Intel, AMX-INT8 | AMX measured (51873562723, leaf 7 EDX `23d14010`); rest inferred | groups | 1 machine, run 51873562723 |
| Xeon 6975P-C | Intel, AMX-INT8 | inferred | groups | 2 machines, run 51854093930 |
| Xeon Platinum 8573C, VM shows AMX | Intel, AMX-INT8 | inferred | groups | no speed claim (below) |
| Xeon Platinum 8573C, VM hides AMX | Intel, no width, AVX-512 VNNI, no AMX | AMX measured (51873562723, leaf 7 EDX `20000010`; 51887485641); VNNI measured (51887485641); width measured (51873562723, 51887485641, raw EAX `00000000`) | groups for Q4_K and Q6_K, rows for Q8_0 | 1 machine, run 51887485641 |
| EPYC 9V45 | no width (EAX 2) | width measured (51873562723) | rows | 1 machine each, runs 51873562723 and 51866894198 |
| Xeon Platinum 8370C | Intel, no width, no AMX | AMX measured (51874971451, leaf 7 EDX `20000010`); no widths leaf (51874971451, max extended leaf `80000008`); rest inferred | groups for Q4_K and Q6_K, rows for Q8_0 | 1 machine each, runs 51854093930 and 51874971451 (groups forced) |
| EPYC 7763 | AMD, no AVX-512 | inferred | groups for Q4_K and Q6_K, rows for Q8_0 | 1 machine, run [51912023545](weight-layout-amd-avx2-2026-12-26.md) |

- **Run 51854093930 logged no CPUID for any machine.** Its build stored groups on every AVX-512 VNNI CPU, so groups on
  its 6975P-C and 8573C machines are no evidence of the AMX bit. Its 8370C bits were not logged either.
- AMX is a marker for the server Xeons that were measured. No kernel here uses it, and it is not why they gain.
- The 256-bit rule does not look at the vendor: any AVX-512 VNNI CPU that reports the width matches. Only AMD was measured
  (EPYC 9V74). On an AMD CPU with cores of two widths, the leaf answers for the core the process is on, unless the firmware
  makes all report the same. Such a machine can choose differently from one start to the next: its speed, never its output.
- **An 8573C gets groups for Q8_0 only where its VM shows AMX.** Later runs, which log CPUID, found 8573C VMs that hide
  it. No decode run of an 8573C logged AMX as visible, so there is no speed claim for one that shows it.
- **Intel with AVX-512 VNNI and no AMX stores Q4_K and Q6_K in groups on the word of one machine**, an 8573C that
  hid AMX. The 8370C, an Ice Lake, gained too, but not in a run made to decide this. The rule is on the CPU's
  features and not on model names: AVX-512 VNNI visible and AMX not visible. So it also takes in **unmeasured CPUs, for
  example Cascade Lake, Tiger Lake and Rocket Lake** (not an exhaustive list). Only their speed is at risk, never their
  output, and `BFI_WEIGHT_LAYOUT=gguf` undoes it.
- **AMD without AVX-512 stores Q4_K and Q6_K in groups on the word of one machine type**, the EPYC 7763. Other such CPUs
  are unmeasured.
- Every other x64 CPU keeps rows. A CPU not in the table is unmeasured.

## Results: run 51873562723

Seven rounds. llama.cpp `b13628` and ik_llama.cpp `4b410dc`, built from source in the job.

What held across the machines of this run:

- **Neoverse-N2, all three machines:** decode was faster than rows, llama.cpp and ik_llama.cpp on all four models. pp512 was
  ahead of both there too.
- **EPYC 9V74, all three machines:** decode was faster than both on Qwen3-0.6B Q4_K_M and Q8_0. 1.7B and 4B overlapped
  llama.cpp on two of the three. ik_llama.cpp led pp512 on every model.
- **Xeon 6973P-C, one machine:** decode was faster than both on the three Q4_K_M models; Q8_0 overlapped llama.cpp.
  ik_llama.cpp had the highest pp512 median on every model; on 0.6B Q4_K_M the ranges overlapped.
  1.7B Q4_K_M pp512 against the build before the layout (`8c4e0b0`): 177.52 (168.64–187.14) → 171.98 (163.41–183.63),
  median 3.1% lower, ranges overlapped, one machine.
- **EPYC 7763, one machine:** that build kept rows, so nothing changed, and bfi was still behind both rivals on the three
  Q4_K_M models.
- **EPYC 9V45:** the build kept rows. This machine had low samples in most cells and nearly everything overlaps. In
  run 51866894198 the rows path decoded only 0.6B Q4_K_M and Q8_0 faster than both; 1.7B and 4B Q4_K_M overlapped, and
  ik_llama.cpp was ahead at pp512 on all four (tables below).
- No model lost pp512 with the ranges apart in this run. The 8573C, below, did in others.

### Neoverse-N2, machine 1

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 77.58 (75.16–78.15) | 110.55 (107.08–112.40) | +42.5% | 83.08 (69.24–85.48) | 64.56 (63.67–64.97) |
| 0.6B Q8_0 | 72.70 (71.62–74.26) | 95.25 (93.37–96.44) | +31.0% | 81.79 (79.48–83.53) | 81.65 (78.27–83.27) |
| 1.7B Q4_K_M | 31.83 (31.36–32.10) | 43.54 (43.18–43.99) | +36.8% | 35.05 (34.50–35.42) | 25.31 (25.21–25.40) |
| 4B Q4_K_M | 14.52 (14.49–14.57) | 20.79 (20.52–20.96) | +43.2% | 16.25 (16.13–16.36) | 11.40 (11.29–11.44) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 420.98 (416.08–424.93) | 426.92 (422.86–428.83) | +1.4%, overlap | 138.18 (133.96–139.50) | 296.64 (292.73–298.23) |
| 0.6B Q8_0 | 431.20 (425.59–433.56) | 435.61 (433.80–440.35) | +1.0% | 160.28 (159.38–160.82) | 321.05 (320.41–322.78) |
| 1.7B Q4_K_M | 184.11 (182.98–186.50) | 187.81 (186.68–188.18) | +2.0% | 77.86 (77.45–78.01) | 116.01 (115.27–116.35) |
| 4B Q4_K_M | 67.65 (67.07–68.16) | 68.68 (67.94–69.05) | +1.5%, overlap | 30.01 (29.91–30.13) | 44.57 (44.42–45.19) |

### Neoverse-N2, machine 2

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 73.99 (73.72–76.24) | 106.66 (100.57–108.07) | +44.2% | 81.02 (70.27–82.17) | 61.75 (46.21–62.90) |
| 0.6B Q8_0 | 72.02 (71.05–72.66) | 94.09 (92.41–98.12) | +30.6% | 80.85 (75.90–82.36) | 78.19 (77.70–83.18) |
| 1.7B Q4_K_M | 30.42 (30.14–30.68) | 42.15 (41.60–43.20) | +38.6% | 34.52 (33.87–35.07) | 24.27 (23.90–24.47) |
| 4B Q4_K_M | 13.90 (13.68–14.03) | 20.29 (19.77–20.51) | +46.0% | 15.89 (15.34–16.11) | 10.86 (10.54–10.97) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 420.08 (417.62–424.55) | 424.50 (419.37–427.17) | +1.1%, overlap | 138.69 (131.66–139.24) | 297.41 (295.75–298.47) |
| 0.6B Q8_0 | 428.55 (422.90–434.01) | 433.88 (422.97–438.92) | +1.2%, overlap | 158.56 (157.74–160.19) | 320.49 (317.62–323.10) |
| 1.7B Q4_K_M | 181.53 (180.58–183.72) | 183.29 (183.00–185.67) | +1.0%, overlap | 77.71 (77.59–77.95) | 115.54 (114.31–115.98) |
| 4B Q4_K_M | 67.04 (66.41–67.82) | 68.26 (66.99–68.52) | +1.8%, overlap | 30.06 (29.91–30.07) | 44.77 (44.44–45.02) |

### Neoverse-N2, machine 3

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 75.29 (72.76–76.04) | 107.74 (106.31–109.35) | +43.1% | 80.82 (72.80–81.88) | 62.04 (50.79–62.70) |
| 0.6B Q8_0 | 72.11 (71.01–73.30) | 95.69 (93.97–98.09) | +32.7% | 81.33 (78.87–82.16) | 80.25 (77.32–80.85) |
| 1.7B Q4_K_M | 30.51 (30.09–30.69) | 42.76 (40.54–43.50) | +40.2% | 34.37 (33.72–34.83) | 24.30 (24.18–24.52) |
| 4B Q4_K_M | 13.99 (13.90–14.03) | 20.58 (20.29–20.84) | +47.1% | 16.05 (15.92–16.18) | 10.93 (10.85–10.95) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 419.88 (414.75–423.79) | 425.97 (404.48–428.06) | +1.5%, overlap | 138.08 (132.13–138.87) | 296.55 (265.41–298.18) |
| 0.6B Q8_0 | 427.72 (423.69–430.04) | 433.56 (425.98–437.91) | +1.4%, overlap | 159.13 (156.21–159.87) | 321.95 (313.54–322.70) |
| 1.7B Q4_K_M | 181.79 (179.24–183.68) | 184.22 (179.24–185.89) | +1.3%, overlap | 77.68 (77.31–77.93) | 115.42 (115.19–115.77) |
| 4B Q4_K_M | 67.40 (66.80–67.94) | 68.02 (67.90–68.30) | +0.9%, overlap | 30.08 (30.01–30.15) | 44.69 (44.23–44.88) |

### EPYC 9V74, machine 1

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 71.99 (71.33–72.63) | 78.17 (75.46–79.98) | +8.6% | 72.69 (70.62–73.36) | 71.14 (69.53–72.17) |
| 0.6B Q8_0 | 51.58 (50.61–51.74) | 52.46 (52.06–53.08) | +1.7% | 46.57 (45.59–46.95) | 49.69 (47.85–50.62) |
| 1.7B Q4_K_M | 28.44 (28.08–28.78) | 31.35 (29.69–31.52) | +10.2% | 30.23 (29.92–30.69) | 29.70 (28.59–30.09) |
| 4B Q4_K_M | 12.61 (12.52–12.68) | 13.85 (12.86–13.91) | +9.8% | 13.73 (13.59–14.01) | 13.50 (12.97–13.58) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 375.81 (365.13–379.54) | 379.86 (358.78–386.45) | +1.1%, overlap | 269.43 (255.21–271.81) | 421.23 (418.73–422.00) |
| 0.6B Q8_0 | 432.19 (428.98–435.80) | 433.57 (429.01–438.85) | +0.3%, overlap | 213.46 (211.71–215.50) | 455.85 (453.29–457.85) |
| 1.7B Q4_K_M | 159.73 (158.57–160.82) | 160.80 (158.36–161.35) | +0.7%, overlap | 100.65 (99.39–101.19) | 174.16 (172.46–174.49) |
| 4B Q4_K_M | 59.33 (59.01–59.60) | 58.98 (58.80–59.75) | −0.6%, overlap | 38.86 (38.31–39.03) | 68.16 (67.88–68.47) |

### EPYC 9V74, machine 2

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 69.98 (69.12–70.33) | 76.14 (75.68–76.56) | +8.8% | 68.37 (67.91–68.65) | 67.24 (66.86–67.44) |
| 0.6B Q8_0 | 50.04 (49.90–50.24) | 51.44 (51.40–51.51) | +2.8% | 43.46 (43.21–43.69) | 48.33 (48.19–48.51) |
| 1.7B Q4_K_M | 27.55 (27.38–27.76) | 30.40 (30.37–30.43) | +10.3% | 29.13 (29.01–29.14) | 28.19 (28.12–28.27) |
| 4B Q4_K_M | 12.45 (12.41–12.49) | 13.59 (13.51–13.62) | +9.2% | 13.32 (13.29–13.34) | 12.94 (12.92–12.97) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 372.71 (368.59–379.42) | 376.15 (374.52–378.70) | +0.9%, overlap | 270.78 (262.06–271.42) | 412.55 (409.57–418.01) |
| 0.6B Q8_0 | 426.80 (415.09–429.55) | 429.48 (427.48–433.52) | +0.6%, overlap | 213.40 (209.62–214.25) | 445.41 (442.40–446.21) |
| 1.7B Q4_K_M | 158.49 (156.96–159.29) | 158.91 (158.41–159.56) | +0.3%, overlap | 99.67 (96.15–100.45) | 171.39 (170.84–171.61) |
| 4B Q4_K_M | 58.96 (58.60–59.05) | 58.72 (58.49–58.99) | −0.4%, overlap | 38.66 (38.63–38.76) | 67.18 (67.01–67.57) |

### EPYC 9V74, machine 3

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 71.17 (70.76–71.59) | 76.01 (74.95–77.32) | +6.8% | 71.14 (69.97–71.49) | 69.58 (68.81–69.99) |
| 0.6B Q8_0 | 49.70 (49.38–50.96) | 51.38 (50.73–52.13) | +3.4%, overlap | 45.29 (45.15–45.73) | 48.28 (46.95–50.02) |
| 1.7B Q4_K_M | 27.97 (27.08–28.33) | 30.53 (28.81–30.67) | +9.2% | 29.58 (28.72–29.91) | 28.97 (28.09–29.23) |
| 4B Q4_K_M | 12.52 (12.49–12.66) | 13.63 (13.27–13.68) | +8.9% | 13.39 (13.30–13.58) | 13.07 (12.77–13.33) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 378.56 (369.51–381.46) | 379.93 (376.70–383.63) | +0.4%, overlap | 270.03 (263.26–271.45) | 421.84 (418.80–422.35) |
| 0.6B Q8_0 | 429.93 (424.67–435.41) | 433.79 (431.46–439.58) | +0.9%, overlap | 213.14 (200.76–214.58) | 453.43 (451.30–455.49) |
| 1.7B Q4_K_M | 159.39 (158.74–160.58) | 159.18 (157.56–160.51) | −0.1%, overlap | 100.56 (99.55–101.36) | 173.92 (172.83–174.34) |
| 4B Q4_K_M | 59.41 (59.04–59.57) | 59.52 (59.25–59.75) | +0.2%, overlap | 38.83 (37.76–38.90) | 67.97 (67.70–68.22) |

### Xeon 6973P-C

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 55.94 (53.40–56.41) | 59.61 (58.67–61.33) | +6.6% | 40.65 (39.22–40.89) | 23.27 (22.64–23.63) |
| 0.6B Q8_0 | 40.12 (38.38–40.40) | 43.59 (42.05–44.01) | +8.6% | 44.34 (42.94–45.19) | 29.83 (29.63–30.56) |
| 1.7B Q4_K_M | 20.68 (20.11–20.99) | 22.82 (22.42–23.26) | +10.3% | 16.19 (16.11–16.51) | 9.61 (9.55–9.67) |
| 4B Q4_K_M | 8.59 (8.40–8.78) | 10.21 (10.15–10.35) | +18.9% | 7.86 (7.73–8.00) | 4.17 (4.13–4.23) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 438.60 (402.37–447.96) | 432.28 (394.66–456.14) | −1.4%, overlap | 458.40 (400.26–465.91) | 462.06 (435.77–498.58) |
| 0.6B Q8_0 | 503.71 (470.67–516.99) | 484.30 (439.94–504.65) | −3.9%, overlap | 463.28 (446.15–470.09) | 572.78 (528.64–589.64) |
| 1.7B Q4_K_M | 177.46 (162.84–179.73) | 171.98 (163.41–183.63) | −3.1%, overlap | 185.78 (178.09–194.99) | 201.03 (196.17–202.43) |
| 4B Q4_K_M | 70.29 (66.43–74.25) | 69.18 (66.03–71.52) | −1.6%, overlap | 70.91 (68.98–73.97) | 77.65 (76.32–78.97) |

### Xeon Platinum 8573C, VM hides AMX: rows on both sides, as that build chose

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 49.33 (47.68–49.70) | 49.45 (48.59–49.74) | +0.2%, overlap | 37.85 (36.93–37.96) | 34.92 (33.10–35.24) |
| 0.6B Q8_0 | 39.15 (37.02–39.38) | 39.16 (38.70–39.52) | +0.0%, overlap | 25.24 (25.05–25.53) | 26.20 (25.98–26.49) |
| 1.7B Q4_K_M | 17.64 (17.56–17.95) | 17.77 (17.66–18.00) | +0.7%, overlap | 14.30 (14.23–14.41) | 13.37 (13.25–13.45) |
| 4B Q4_K_M | 7.44 (7.40–7.48) | 7.43 (7.35–7.46) | −0.1%, overlap | 6.38 (6.30–6.42) | 6.00 (5.98–6.05) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 357.47 (351.74–361.27) | 358.09 (355.89–360.68) | +0.2%, overlap | 239.31 (225.76–239.92) | 393.65 (392.14–394.69) |
| 0.6B Q8_0 | 405.71 (398.95–414.78) | 406.87 (399.58–412.22) | +0.3%, overlap | 151.19 (150.26–151.65) | 462.82 (458.75–467.34) |
| 1.7B Q4_K_M | 159.00 (156.54–160.18) | 158.14 (154.40–159.42) | −0.5%, overlap | 90.23 (89.44–91.26) | 168.37 (167.03–169.25) |
| 4B Q4_K_M | 62.38 (61.83–63.03) | 62.10 (61.79–63.08) | −0.4%, overlap | 34.81 (33.96–35.94) | 66.29 (65.83–67.30) |

### EPYC 9V45, groups forced

This is why it keeps rows: 4B decoded 15% slower from groups.

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 95.19 (65.29–100.34) | 89.33 (81.59–93.37) | −6.2%, overlap | 85.43 (83.11–86.79) | 92.06 (90.25–95.14) |
| 0.6B Q8_0 | 67.55 (48.45–69.23) | 68.83 (52.73–70.87) | +1.9%, overlap | 56.36 (45.48–57.48) | 61.48 (49.78–65.46) |
| 1.7B Q4_K_M | 38.00 (35.68–39.51) | 32.92 (32.04–36.44) | −13.4%, overlap | 35.21 (33.59–37.75) | 35.82 (34.04–39.45) |
| 4B Q4_K_M | 17.03 (16.11–19.00) | 14.44 (14.07–15.27) | −15.2% | 16.62 (15.16–17.98) | 15.97 (14.82–16.62) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 678.48 (582.95–699.01) | 687.72 (654.66–707.83) | +1.4%, overlap | 478.80 (464.49–503.58) | 816.65 (802.40–836.52) |
| 0.6B Q8_0 | 719.62 (639.49–760.55) | 723.62 (691.99–756.43) | +0.6%, overlap | 296.63 (291.73–302.81) | 851.53 (817.29–864.60) |
| 1.7B Q4_K_M | 302.60 (294.55–310.54) | 295.18 (292.42–333.17) | −2.5%, overlap | 173.73 (170.18–183.68) | 331.88 (318.98–352.48) |
| 4B Q4_K_M | 110.57 (107.38–117.50) | 108.56 (107.64–112.04) | −1.8%, overlap | 67.85 (66.19–70.40) | 132.63 (131.30–137.18) |

Rows in run 51866894198:

| Model | tg128 rows | llama.cpp | ik_llama | pp512 rows / llama.cpp / ik_llama, medians |
|---|---|---|---|---|
| 0.6B Q4_K_M | 95.85 (92.31–102.61) | 81.22 (78.72–85.38) | 85.26 (80.44–90.18) | 673 / 471 / 800 |
| 0.6B Q8_0 | 68.08 (64.42–70.53) | 54.63 (51.56–56.43) | 59.34 (56.50–62.39) | 726 / 295 / 839 |
| 1.7B Q4_K_M | 38.88 (37.49–40.22) | 35.66 (35.15–37.46) | 37.60 (37.51–38.79) | 306 / 176 / 332 |
| 4B Q4_K_M | 17.53 (17.16–17.86) | 17.11 (17.06–17.34) | 17.17 (16.70–17.44) | 109 / 67 / 133 |

### EPYC 7763: no AVX-512, rows on both sides

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 46.70 (46.21–46.94) | 46.66 (46.34–47.12) | −0.1%, overlap | 56.42 (54.99–56.95) | 54.80 (53.98–55.45) |
| 0.6B Q8_0 | 45.60 (45.22–45.99) | 45.53 (44.76–45.80) | −0.2%, overlap | 40.97 (40.37–41.20) | 42.66 (42.18–43.10) |
| 1.7B Q4_K_M | 18.52 (17.46–18.62) | 18.51 (18.35–18.56) | −0.1%, overlap | 22.06 (21.94–22.22) | 22.22 (21.96–22.31) |
| 4B Q4_K_M | 8.42 (8.37–8.46) | 8.42 (8.36–8.45) | +0.0%, overlap | 9.79 (9.74–9.87) | 9.99 (9.98–10.03) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 185.49 (182.45–186.79) | 186.63 (183.17–187.87) | +0.6%, overlap | 174.59 (163.25–176.71) | 208.31 (203.32–209.17) |
| 0.6B Q8_0 | 139.57 (137.44–140.13) | 140.39 (139.40–140.71) | +0.6%, overlap | 132.10 (131.62–132.78) | 183.65 (182.25–183.94) |
| 1.7B Q4_K_M | 82.50 (82.20–82.71) | 82.11 (81.47–82.38) | −0.5%, overlap | 62.62 (62.34–62.72) | 81.29 (80.14–81.74) |
| 4B Q4_K_M | 30.90 (30.74–31.07) | 31.13 (30.93–31.18) | +0.7%, overlap | 24.07 (23.94–24.12) | 31.50 (31.26–31.70) |

## Results: run 51854093930

An earlier commit of this layout with the same group kernels, stored on every AVX-512 VNNI CPU. Seven rounds for 0.6B, five
for 1.7B and 4B. It logged no CPUID, so no heading here says which bits a machine reported.

### Xeon 6975P-C, machine 1

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 59.69 (59.37–60.04) | 65.37 (64.38–66.06) | +9.5% | 42.45 (40.94–43.64) | 31.22 (27.18–34.47) |
| 0.6B Q8_0 | 44.13 (43.91–44.30) | 50.21 (49.47–50.37) | +13.8% | 50.77 (49.79–52.01) | 36.84 (36.32–37.28) |
| 1.7B Q4_K_M | 22.47 (22.16–22.64) | 25.58 (24.36–25.88) | +13.8% | 16.84 (16.39–16.97) | 10.60 (10.25–10.66) |
| 4B Q4_K_M | 9.26 (9.16–9.30) | 11.27 (11.14–11.51) | +21.7% | 8.09 (8.04–8.14) | 4.88 (4.67–4.94) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 443.01 (437.32–447.45) | 441.53 (431.39–443.41) | −0.3%, overlap | 473.68 (471.93–475.71) | 494.86 (441.27–498.19) |
| 0.6B Q8_0 | 501.83 (496.39–506.25) | 502.80 (496.28–508.68) | +0.2%, overlap | 472.65 (471.44–476.09) | 583.78 (572.89–588.71) |
| 1.7B Q4_K_M | 193.23 (184.85–193.95) | 192.48 (188.27–194.11) | −0.4%, overlap | 199.46 (196.83–200.65) | 208.61 (205.38–211.18) |
| 4B Q4_K_M | 75.00 (73.78–76.34) | 73.54 (73.17–75.79) | −1.9%, overlap | 79.30 (78.17–79.86) | 80.98 (80.41–81.84) |

### Xeon 6975P-C, machine 2

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 58.42 (58.18–59.21) | 63.21 (61.30–64.24) | +8.2% | 40.65 (38.42–41.10) | 25.89 (24.73–28.17) |
| 0.6B Q8_0 | 43.22 (42.56–43.39) | 47.81 (47.29–48.32) | +10.6% | 47.77 (45.80–49.37) | 35.66 (34.66–35.85) |
| 1.7B Q4_K_M | 21.41 (21.40–22.07) | 23.85 (23.57–25.32) | +11.4% | 16.26 (15.58–16.47) | 10.36 (10.34–10.39) |
| 4B Q4_K_M | 9.00 (8.82–9.06) | 10.90 (10.79–11.08) | +21.1% | 7.86 (7.59–7.93) | 4.76 (4.74–4.82) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 435.40 (411.22–441.23) | 434.69 (425.56–439.12) | −0.2%, overlap | 465.17 (455.26–473.64) | 489.53 (487.01–493.36) |
| 0.6B Q8_0 | 503.58 (489.76–506.20) | 502.76 (484.19–505.85) | −0.2%, overlap | 469.73 (463.40–473.20) | 578.31 (575.05–587.89) |
| 1.7B Q4_K_M | 179.97 (178.55–187.36) | 180.79 (177.72–190.83) | +0.5%, overlap | 196.19 (192.39–199.30) | 206.02 (203.55–206.69) |
| 4B Q4_K_M | 73.10 (71.25–73.55) | 72.02 (71.80–73.22) | −1.5%, overlap | 77.61 (75.02–79.72) | 80.56 (79.60–81.09) |

### Xeon Platinum 8573C, machine 1

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 49.68 (49.23–49.92) | 54.68 (53.23–54.79) | +10.1% | 38.50 (37.92–38.57) | 35.14 (33.98–35.46) |
| 0.6B Q8_0 | 39.36 (39.00–39.61) | 44.76 (43.46–45.17) | +13.7% | 25.83 (25.67–25.90) | 26.59 (26.51–26.76) |
| 1.7B Q4_K_M | 17.68 (17.66–17.85) | 21.31 (21.25–21.37) | +20.5% | 14.48 (14.16–14.58) | 13.52 (13.42–13.57) |
| 4B Q4_K_M | 7.42 (7.33–7.49) | 9.69 (9.52–9.78) | +30.6% | 6.49 (6.45–6.60) | 6.06 (6.02–6.14) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 365.17 (358.27–370.01) | 358.36 (345.11–364.99) | −1.9%, overlap | 249.96 (247.02–251.76) | 403.64 (337.38–404.05) |
| 0.6B Q8_0 | 414.53 (409.74–418.40) | 411.90 (410.17–417.69) | −0.6%, overlap | 153.84 (153.36–154.96) | 476.15 (473.13–477.41) |
| 1.7B Q4_K_M | 159.52 (158.62–160.51) | 153.65 (151.32–155.36) | −3.7% | 91.41 (90.99–95.17) | 170.57 (168.38–171.32) |
| 4B Q4_K_M | 62.73 (62.05–63.70) | 61.37 (60.50–62.53) | −2.2%, overlap | 36.64 (35.24–37.16) | 66.87 (66.44–68.08) |

### Xeon Platinum 8573C, machine 2

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 50.15 (48.47–52.31) | 56.08 (53.05–58.27) | +11.8% | 38.40 (36.49–38.49) | 34.16 (32.30–35.10) |
| 0.6B Q8_0 | 39.53 (38.58–41.14) | 45.12 (43.45–47.06) | +14.1% | 44.31 (42.83–45.77) | 25.61 (24.90–26.30) |
| 1.7B Q4_K_M | 17.92 (17.61–18.38) | 21.16 (20.73–21.42) | +18.1% | 14.37 (14.16–14.66) | 12.98 (12.93–13.17) |
| 4B Q4_K_M | 7.45 (7.42–7.48) | 9.45 (9.44–9.59) | +26.8% | 6.57 (6.50–6.75) | 5.89 (5.85–5.99) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 371.42 (357.96–386.98) | 373.50 (357.49–388.11) | +0.6%, overlap | 374.18 (368.19–408.55) | 400.44 (397.70–431.30) |
| 0.6B Q8_0 | 426.58 (411.13–456.36) | 421.99 (405.76–453.14) | −1.1%, overlap | 372.07 (361.87–397.79) | 471.57 (454.69–502.15) |
| 1.7B Q4_K_M | 163.23 (160.74–170.06) | 157.12 (154.05–165.36) | −3.7%, overlap | 156.33 (154.40–157.80) | 170.53 (169.59–171.85) |
| 4B Q4_K_M | 63.66 (63.31–64.13) | 62.61 (61.95–63.00) | −1.6% | 62.13 (61.12–65.59) | 67.54 (67.28–72.04) |

### Xeon Platinum 8370C

It gained on Q4_K_M and not on Q8_0, so only K-quants are stored in groups here.

| tg128 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 43.07 (41.61–43.81) | 49.90 (49.19–50.66) | +15.9% | 42.73 (42.09–43.05) | 36.84 (32.66–37.18) |
| 0.6B Q8_0 | 36.33 (35.62–37.40) | 36.11 (35.83–36.99) | −0.6%, overlap | 28.04 (27.86–28.36) | 26.78 (26.34–27.09) |
| 1.7B Q4_K_M | 16.38 (16.10–16.68) | 19.66 (19.55–19.77) | +20.0% | 16.87 (16.75–16.90) | 14.43 (14.37–14.49) |
| 4B Q4_K_M | 6.83 (6.78–7.09) | 9.10 (9.06–9.28) | +33.2% | 7.63 (7.55–7.75) | 6.67 (6.65–6.85) |

| pp512 | Rows | Layout | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M | 274.49 (270.13–276.21) | 270.49 (268.44–272.86) | −1.5%, overlap | 213.22 (205.41–213.62) | 323.64 (322.13–326.07) |
| 0.6B Q8_0 | 289.70 (286.17–291.23) | 287.01 (285.65–291.34) | −0.9%, overlap | 163.07 (161.05–163.52) | 343.25 (341.85–345.30) |
| 1.7B Q4_K_M | 124.81 (122.86–125.21) | 123.72 (123.16–124.14) | −0.9%, overlap | 79.23 (78.57–79.51) | 136.81 (136.01–137.26) |
| 4B Q4_K_M | 49.10 (48.97–49.16) | 49.33 (48.93–49.47) | +0.5%, overlap | 30.62 (30.60–30.64) | 54.08 (53.83–54.17) |

### Xeon Platinum 8370C, Q4_K and Q6_K alone in groups: run 51874971451

Supporting evidence only: run 51887485641 (below), whose limits were set before it, decided whether such CPUs store K-quants
as groups. This one ran before that, with two more bfi variants in its rounds, and its log has the AMX bit (0) but not the
AVX-512 VNNI bit. It also has a maximum extended leaf of `80000008`, so this CPU reports no widths leaf (8000_001A).

| | Rows | K-quant groups | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M tg128 | 43.50 (41.49–43.83) | 51.45 (49.68–52.15) | +18.3% | 44.22 (42.35–44.96) | 38.08 (36.99–38.54) |
| 1.7B Q4_K_M tg128 | 16.59 (16.21–16.84) | 20.01 (19.36–20.23) | +20.6% | 17.55 (16.50–17.67) | 15.07 (14.77–15.22) |
| 4B Q4_K_M tg128 | 7.11 (6.84–7.24) | 9.35 (9.24–9.47) | +31.5% | 7.83 (7.71–7.91) | 6.98 (6.87–7.01) |
| 0.6B Q4_K_M pp512 | 276.33 (273.70–279.15) | 275.14 (269.73–279.32) | −0.4%, overlap | 215.72 (211.49–216.08) | 326.32 (322.95–327.78) |
| 1.7B Q4_K_M pp512 | 124.89 (124.29–125.51) | 125.06 (122.39–125.70) | +0.1%, overlap | 79.38 (79.13–79.68) | 137.16 (136.78–137.55) |
| 4B Q4_K_M pp512 | 49.23 (48.95–49.35) | 49.11 (48.90–49.42) | −0.2%, overlap | 30.66 (30.59–30.85) | 54.00 (53.62–54.14) |

## Intel without AMX: run 51887485641

The run that decided it: a Xeon Platinum 8573C whose VM hides AMX (logged: AMX-INT8 0, AVX-512 VNNI 1), one machine, 2
threads, seven rounds. The job built `34c604a`, older than the attention changes (`0640727`, `2764907`): the speeds below,
decode included, are historical, and today's were not measured on this CPU. The groups were forced: "Groups" was
`BFI_WEIGHT_LAYOUT=q4k6k` (Q4_K and Q6_K in groups, Q8_0 in rows), a value only that benchmark build knew, and "Rows" was
the same binary with `=gguf`. A release build ignores `q4k6k` (it warns and chooses by itself); `gguf` gets rows.

| | Rows | Groups | Change | llama.cpp | ik_llama |
|---|---|---|---|---|---|
| 0.6B Q4_K_M tg128 | 49.63 (47.85–50.04) | 53.95 (52.41–54.88) | +8.7% | 38.27 (37.16–38.65) | 35.16 (33.72–35.24) |
| 1.7B Q4_K_M tg128 | 17.63 (17.50–17.85) | 20.99 (20.75–21.33) | +19.1% | 14.43 (13.99–14.67) | 13.39 (13.28–13.60) |
| 4B Q4_K_M tg128 | 7.42 (7.31–7.44) | 9.58 (9.41–9.67) | +29.1% | 6.41 (6.20–6.51) | 6.01 (5.83–6.06) |
| 0.6B Q8_0 tg128 | 39.16 (38.62–39.37) | 39.17 (38.47–39.28) | +0.0%, overlap | 25.72 (25.25–25.84) | 26.57 (26.37–26.77) |
| 0.6B Q4_K_M pp512 | 358.84 (336.75–363.14) | 360.90 (350.33–367.10) | +0.6%, overlap | 249.14 (240.52–251.38) | 400.15 (393.75–403.21) |
| 1.7B Q4_K_M pp512 | 157.59 (154.00–159.72) | 153.21 (150.98–155.21) | −2.8%, overlap | 92.28 (90.26–94.09) | 169.47 (166.89–170.78) |
| 4B Q4_K_M pp512 | 62.26 (61.76–62.83) | 60.96 (60.27–61.37) | −2.1% | 35.92 (35.34–36.75) | 66.51 (65.93–67.45) |
| 0.6B Q8_0 pp512 | 409.72 (406.19–416.63) | 410.76 (404.06–416.91) | +0.3%, overlap | 152.36 (149.65–154.26) | 470.28 (463.53–478.15) |

- On this one machine, 128 tokens decoded faster than from rows and than llama.cpp and ik_llama.cpp on the three Q4_K_M
  models, all with the ranges apart; ik_llama.cpp led pp512 on all of them.
- **Long prompts read more slowly in that build: 1.7B by 3.4%, 4B by 2.1%, both with the ranges apart.** For 1.7B that was
  the job's runs by prompt length, 160.8 (158.8–161.5) → 155.4 (153.2–156.0) at 512 tokens; in the table above it lost 2.8%
  and overlapped. The time was won back after 12 generated tokens on 1.7B and 6 on 4B. The limits set before the run were
  4% and 16 tokens.
- 8-token prompt medians: 104.4 → 167.6, 39.3 → 73.1 and 16.5 → 33.1 tokens/s. Load medians: 356 → 265 ms, 744 → 453 ms
  and 1500 → 837 ms. No min–max is given for these. Peak memory was the same.

## The 8573C read long prompts more slowly from groups

Rows → groups, pp512, medians. "Loss" is the extra time for 512 prompt tokens.

| Model | Run | pp512 | Change | Loss |
|---|---|---|---|---|
| 1.7B Q4_K_M | 51854093930, machine 1 | 159.52 → 153.65 | −3.7%, ranges apart | 122 ms |
| 1.7B Q4_K_M | 51854093930, machine 2 | 163.23 → 157.12 | −3.7%, overlap | 122 ms |
| 1.7B Q4_K_M | 51874278163 (probe 1) | 156.8 (154.58–158.03) → 153.6 (150.93–154.94) | −2.0%, overlap | 68 ms |
| 1.7B Q4_K_M | 51881760322 (probe 2) | 157.04 (150.57–158.94) → 153.64 (152.55–155.81) | −2.2%, overlap | 72 ms |
| 4B Q4_K_M | 51854093930, machine 1 | 62.73 → 61.37 | −2.2%, overlap | 181 ms |
| 4B Q4_K_M | 51854093930, machine 2 | 63.66 → 62.61 | −1.6%, ranges apart | 135 ms |
| 4B Q4_K_M | 51874278163 (probe 1) | 62.59 (62.39–63.00) → 61.39 (60.66–62.01) | −1.9%, ranges apart | 160 ms |
| 4B Q4_K_M | 51881760322 (probe 2) | 62.94 (62.59–63.40) → 61.97 (61.39–62.43) | −1.5%, ranges apart | 127 ms |

- **Cause unknown; it followed the storage.** Packing was ruled out: it was cheaper from groups (99 against 126 thread-ms
  on 1.7B). So were page faults: their number was the same, and with freed memory held by the allocator the loss was still
  there (1.7B −2.5%, 4B −2.3%). The extra time was in the prompt kernels, in products with a side of 6,144 (1.7B) or 9,728
  (4B).
- **A long prompt with a short answer was slightly slower on this CPU.** The time was won back after about 13 generated
  tokens on 1.7B and 6 on 4B (machine 1, after 512 prompt tokens). Had the loss grown with the prompt's length, 4,096
  tokens would have cost 0.5 to 1.0 s on 1.7B and 1.0 to 1.4 s on 4B; that length was not measured.
- The rule set beforehand, at most 3% of pp512 for at least 20% of decode, was **not met** on 1.7B: machine 1 lost 3.7%,
  and machine 2 gained 18.1%. The layout was accepted here on the break-even instead.

## Load time and memory

Milliseconds, rows → layout, both from the same build in the same job.

| CPU | 0.6B Q4_K_M | 0.6B Q8_0 | 1.7B Q4_K_M | 4B Q4_K_M |
|---|---|---|---|---|
| Neoverse-N2, machine 1 | 245 (240–254) → 237 (234–252), overlap | 339 (334–345) → 210 (208–216) | 494 (481–498) → 453 (448–459) | 982 (976–1035) → 867 (859–885) |
| EPYC 9V74, machine 1 | 292 (289–310) → 240 (236–251) | 407 (399–441) → 342 (335–347) | 614 (603–619) → 454 (447–456) | 1284 (1272–1297) → 876 (867–897) |
| Xeon 6973P-C | 300 (296–315) → 228 (223–232) | 425 (424–466) → 322 (320–342) | 685 (664–716) → 404 (392–415) | 1368 (1326–1425) → 752 (741–793) |
| Xeon 6975P-C, machine 1 (51854093930) | 262 (260–269) → 194 (190–196) | 368 (365–373) → 278 (273–280) | not measured | 1205 (1197–1208) → 648 (646–656) |
| Xeon Platinum 8573C, machine 1 (51854093930) | 350 (348–356) → 260 (257–264) | 483 (481–491) → 350 (345–354) | not measured | 1495 (1490–1505) → 822 (816–833) |

Peak resident memory of a process was the same (x64: 834, 1297, 2193 and 4845 MB), and so was the engine's own count of the weights
it keeps (374, 605, 1051 and 2377 MB). A clone of a weight shares its groups. Resident memory after a
prompt was not measured.

## Short prompts

An 8-token prompt no longer packs a tile. Rows → layout, tokens/s, both from the same build, run 51873562723:

| CPU | 0.6B Q4_K_M | 0.6B Q8_0 | 1.7B Q4_K_M | 4B Q4_K_M |
|---|---|---|---|---|
| Neoverse-N2, machine 1 | 166.6 (163.3–168.0) → 232.7 (227.7–233.3) | 161.0 (160.2–162.1) → 226.7 (223.8–228.6) | 65.8 (65.2–66.0) → 104.0 (102.6–105.1) | 27.8 (27.4–27.8) → 47.1 (46.4–47.5) |
| EPYC 9V74, machine 1 | 136.1 (120.3–137.8) → 184.8 (183.8–186.2) | 77.2 (76.4–77.8) → 185.6 (183.9–188.8) | 50.9 (50.7–51.4) → 76.9 (76.6–77.1) | 21.4 (21.1–21.6) → 33.8 (33.6–34.0) |
| Xeon 6973P-C | 105.4 (100.0–107.6) → 185.3 (172.4–187.9) | 54.7 (48.9–55.3) → 172.6 (159.9–173.9) | 40.2 (36.3–42.6) → 78.7 (70.8–79.3) | 17.0 (16.7–17.5) → 35.1 (33.7–35.6) |

At 128 tokens no cell of these CPUs was slower with the ranges apart.

## What picking a step cost

Groups have two candidate steps, with and without prefetch, timed as in `decode-steps-2026-12-25.md`. Milliseconds the slower
candidates added over one process, the sum over region shapes of the medians of 20 processes, run 51873562723:

| CPU | 0.6B Q4_K_M | 0.6B Q8_0 | 4B Q4_K_M |
|---|---|---|---|
| Neoverse-N2, 3 machines, groups | 5.4–5.6 | 1.7–1.9 | 19.4–22.2 |
| EPYC 9V74, 3 machines, groups | 4.2–4.7 | 1.5–5.3 | 10.2–17.8 |
| Xeon 6973P-C, groups | 2.0 | 6.0 | 15.4 |
| EPYC 9V45, rows | 8.0 | 27.1 | 22.2 |
| Xeon Platinum 8573C without AMX, rows | 40.2 | 20.9 | 118.6 |

## Open

- Intel CPUs with AVX-512 VNNI visible and AMX not, other than the 8573C and the 8370C (for example Cascade Lake, Tiger
  Lake, Rocket Lake): not timed. The automatic mix there, K-quants in groups beside large Q8_0 matrices in rows, is not
  known to have run on CI; each half was tested separately, on other CPUs.
- Neoverse-V3, other arm64 CPUs and desktop x64 CPUs: no whole-model comparison of this build.
- CI logs the CPUID bits with every x64 test and benchmark (`scripts/cpuid-bits.sh`). Quote a speed with them.
