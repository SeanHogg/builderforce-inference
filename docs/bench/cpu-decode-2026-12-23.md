# CPU decode, AI-15: fused decode path, persistent team, quantized KV cache (2026-12-23)

Every number here was measured on the machine below. Nothing is estimated.

## Machine and conditions

- AMD Ryzen 7 7735HS (8 physical / 16 logical cores, AVX2 + FMA + F16C), 64 GB RAM, Windows 11 Pro 10.0.26300, rustc 1.95.0, `--release`. 8 threads (`BFI_THREADS=8`) unless a row says otherwise.
- **The machine was heavily loaded the whole time.** Other sessions were running builds, tests and benches. Total CPU, sampled with `Get-Counter '\Processor(_Total)\% Processor Time'` before each round, ranged from 17 to 100 % and is printed per round. A single run can be 3× off. Every comparison below is therefore **interleaved round-robin**: inside a round each variant runs back to back on the same model. Medians are the headline, and all runs are listed so the spread is visible.
- Decode A/Bs use `crates/bfi-models/examples/decode_profile.rs`. It prefills a prompt and then times `n_decode` single-token forwards, and it reports forward tok/s. That is the forward pass only; the sampler is timed separately.
- E2E uses `bfi bench <gguf> --pp 512 --tg 128` and `llama-bench -p 512 -n 128 -t 8 -r 1` (llama.cpp b13628, ik_llama.cpp).

## Step 1: profile (per-token time by op)

`decode_profile <gguf> 64` on HEAD 6731586 (before this work), during a quiet-ish moment. Shapes are `[n_out, n_in]`. The ms columns are summed per token.

| op | Qwen3-0.6B Q4_K_M | Qwen3-0.6B Q8_0 | Bonsai-1.7B Q1_0 |
|---|---|---|---|
| **forward ms/token (tok/s)** | **55.6 (17.97)** | **79.6 (12.56)** | **102.2 (9.78)** |
| matmul gate/up `[3072,1024]` (`[6144,2048]` Bonsai) | 10.6 | 17.7 | 32.2 |
| lm_head `[151936,1024]` (Q6_K / Q8_0 / Q1_0) | 8.5 | 11.5 | 11.1 |
| attention (28 layers) | 5.7 | 6.2 | 5.9 |
| q `[2048,1024]` | 5.4 | 8.2 | — |
| o `[1024,2048]` | 4.9 | 7.5 | `[2048,2048]` 16.9 |
| k/v `[1024,1024]` | 4.2 | 8.3 | `[1024,2048]` 8.9 |
| down `[1024,3072]` (Q6_K / Q4_K) | 3.1 + 2.5 | 8.3 | `[2048,6144]` 16.1 |
| Q6_K `[1024,1024]` | 1.6 | — | — |
| rope (56 calls, ~46 µs each: `powf`/`sin_cos` per head) | 2.6 | 2.8 | 2.7 |
| swiglu (28 calls, ~78 µs each: a rayon `zip_map`) | 2.2 | 2.6 | 3.0 |
| rms_norm (113 calls) | 0.54 | — | — |
| add | 0.35 | — | — |
| outside the backend (residual clones, KV prefix copy, logits row) | 3.56 | 5.5 | 3.9 |
| greedy sampler (full-vocab copies) | 1.07 | 1.2 | — |
| one empty rayon fork-join | 9.6 µs | 18.8 µs | 39.3 µs |

How to read it:
- About 150 parallel regions run per token. At 10–40 µs per empty fork-join, synchronisation alone costs 1.5–6 ms per token.
- rope, swiglu and the out-of-backend copies together cost ~8 ms of a 56 ms token, and none of that is matmul.
- The matmul kernel itself is in the KERNELS workstream (`simd/**`, `qmatmul.rs`). Q4_K decode reaches ~19 GB/s on 4096². **Q1_0 decode reaches only ~3 GB/s**, and that is Bonsai's gap.

## Step 2: fewer sync points

What changed (all kept):
1. **One decode matvec path, `cpu/gemv.rs`.** A one-token `matmul_q` and the new fused ops (`Backend::matmul_many`, `matmul_swiglu`, `matmul_add`) quantize the activation **once** per needed format (Q8_K and/or Q8_0). They then run every weight of the call (q+k+v, or gate+up) as **one** parallel region of row chunks, and apply the epilogue in the same task: store, `+ residual`, or `silu(g)·u`. The multi-token path in `matmul.rs`/`qmatmul.rs` no longer has a 1-token branch. In `qmatmul.rs` (KERNELS' file) I removed only its `n_tokens <= 1` decode branch.
2. **Models use them** (`qwen3.rs`, `qwen35/mod.rs`): QKV is one region, gate+up+SiLU·mul is one, and o-proj+residual and down+residual are one each. The residual clones and the separate swiglu/add ops are gone.
3. **rope** (`cpu/rope.rs`) builds one `(sin, cos)` table per token (scratch, reused across calls) instead of `powf`/`sin_cos` per head. Bit-identical to the old loop (regression test vs a verbatim copy of it).
4. **A persistent spinning team** (`team.rs`, used by `par::for_each_task`) for the decode regions. Its workers spin for 2 ms between regions and then park. Tasks are claimed from one `epoch | index` atomic word. A nested or concurrent caller is refused and falls back to rayon.
5. **elementwise `map`/`zip_map` only split above 32 Ki elements** (`par::MIN_PAR_ELEMS`). Decode vectors (1–6 Ki) run serially instead of paying a fork-join.
6. **Attention reads the KV cache in place** (`Backend::attention_cached`): no per-token prefix copy. It is parallel over (token, KV-head group) tasks on the team.
7. **The LM head goes through gemv** (one region, Q8_K activation once), and `tutil::logit_rows` moves the logits Vec instead of copying a row.

Numerics: the fused ops run the same tile call at T = 1 and the same float epilogue as `matmul_q` + `add`/`swiglu`. So they are **bit-identical** to the unfused ops and to the corresponding prefill row. Regression tests in `cpu/gemv_tests.rs` cover Q4_K, Q6_K, Q8_0, Q1_0, Q5_K, PQ2_0 and F32 mixed in one call, single-thread vs parallel, and decode vs prefill row.

Measured (forward tok/s, `decode_profile <gguf> 64`, interleaved):

| step | Q4_K_M | Q8_0 | Bonsai Q1_0 | runs / load |
|---|---|---|---|---|
| base (6731586) → s1 (fusions, rope table, swiglu/add fused, no clones), quiet round | 17.22 → **21.82** | 11.21 → **14.70** | 7.18 → **9.88** | load 17–31 % |
| base → s3 (+ team, parallel in-place attention, lm_head via gemv), 5 rounds, median | 10.17 → **13.78** | 6.14 → **9.15** | 5.53 → **8.91** | load 17–100 % |
| s2 (s1 + serial attention at short context) | 12.33 | 9.04 | 7.93 | same 5 rounds; **dropped**: parallel attention on the team (s3) was faster |

s3 runs, all values: Q4_K_M base [5.97 15.02 8.30 17.09 10.17], s3 [12.30 23.88 13.07 13.78 14.05]. Q8_0 base [5.47 6.19 7.73 1.05 6.14], s3 [9.15 13.05 10.87 8.39 8.92]. Bonsai base [5.53 4.25 9.86 4.59 7.13], s3 [14.16 5.18 7.50 15.25 8.91]. Loads per round: 89/80/79, 17/79/49, 96/88/17, 82/100/74, 65/66/64.

From the s1 profile: rope went from 2.5 to 0.5 ms/token, swiglu's separate op disappeared, and "outside the backend" went from 3.5 to 1.3–1.5 ms.

**Persistent per-token region (one region for the whole layer): not done.** The team already makes each region start in about one atomic publish. The serial pieces between regions (norms, rope, attention at short context) are each a few µs. A whole-layer region would need barriers inside it that cost about as much as the region starts they replace.

### Bug found and fixed after the measurement: team region race (88afc46)

The golden greedy test panicked in `par::for_each_task` with "each task runs once". The cause: a worker late from a small region could read the next, larger region's `n_tasks` while the claim word still held the small region's epoch. It then claimed an index past the small region's end and ran a task of the new region twice. The fix: the owner closes the old region (`word |= CLOSED`) before changing `n_tasks`/`job`. `regression_a_small_region_followed_by_a_large_one_runs_each_task_once` fails 3/3 without the fix and passes 5/5 with it. The fix is one atomic op per region and does not change the measurements above.

## Step 3: quantized KV cache

- `BFI_KV_TYPE=f32|f16|q8_0` (`crates/bfi-models/src/kv_cache.rs`, default **f32**). `Backend::kv_store` packs rows into the cache: f16, or ggml `block_q8_0` (34 bytes per 32 values, `d = amax/127`, round). `attention_cached` reads every format in place (`cpu/kv.rs`). For Q8_0, K is dotted as quantized rows through the gemv `Kernel`, and V rows are dequantized one at a time. A head dim that is not a multiple of 32 falls back to f32.
- **GQA-group attention** (`cpu/attention.rs`, s4): one task per (token, KV head) computes the scores of all its query heads from each K row read once, and accumulates each V row once. Before, each query head re-read its K/V rows. The float op order per query head is unchanged; this is covered by a regression test vs the verbatim former loop, with group sizes 1, 2, 3 and 8.

Decode at depth (`decode_profile <gguf> 32 2048`: 2048-token prompt, then 32 decodes), 3 interleaved rounds, forward tok/s:

| variant | Q4_K_M runs | median | Bonsai Q1_0 runs | median |
|---|---|---|---|---|
| s3 attention (per query head), f32 KV | 4.81 7.89 6.07 | 6.07 | 4.94 2.48 4.37 | 4.37 |
| **s4 GQA-group attention, f32 KV** | 6.87 3.25 7.44 | **6.87** (+13 %) | 8.13 4.99 5.02 | **5.02** (+15 %) |
| s4, `BFI_KV_TYPE=q8_0` | 9.16 8.36 7.22 | **8.36** (+22 % over f32) | 5.59 5.53 4.91 | **5.53** (+10 %) |

Loads per round: 89/88, 66/68, 63/75 %. One earlier interleaved round also had f16: Q4_K_M f16 3.40 vs f32 6.42 and q8_0 6.40 (load 64 %). The f16 cache is slower because widening is a software half conversion per element.

Short-context check (s3 vs s4, `decode_profile 64`, 5 rounds, load 25–99 %): Q4_K_M 21.94 → 24.82, Q8_0 15.44 → 13.85, Bonsai 11.08 → 11.29 (medians). That is inside the noise, as expected: at ~70 tokens attention is a small part of the token time.

**Golden greedy** (`BFI_GOLDEN_GGUF=Qwen3-0.6B-Q4_K_M cargo test --release -p bfi-runtime --test golden_greedy -- --ignored`, at 88afc46; floor ≥ 8/20 identical and mean common prefix ≥ 20):

| KV | identical | mean common prefix | floor |
|---|---|---|---|
| f32 (default) | 8/20 | 25.45 | ✓ (same as the kernels' f0a9346 number) |
| f16 | 8/20 | 25.40 | ✓ |
| q8_0 | 4/20 | 18.15 | ✗ |

Decision: **f32 stays the default**, so numerics are exact and "prefill of n == n decodes" holds. f16 meets the floor but is slower on this CPU (no hardware half widening in the loop). q8_0 is the fastest at depth (+10–22 %) but misses the greedy floor, so it stays **opt-in** (`BFI_KV_TYPE=q8_0`) for long contexts where memory and bandwidth matter more than exact agreement. A second reason to keep it opt-in: the prefix cache (`bfi-prefix`) clones KV caches whole.

## Step 4: LM head and logits

- The LM head runs on the gemv path: one parallel region, with the Q8_K activation quantized once (Q6_K head on Q4_K_M).
- `logit_rows` hands the model's logits Vec over by value: no per-token copy of the 151 936 floats.
- The greedy sampler (`bfi-runtime/src/sample.rs`) takes a fast path when temperature ≤ 0 and no penalty or id-union grammar applies. It runs argmax straight over the logits with no candidate vector. The profile emulation measured the old path at 1.07–1.2 ms per token. Regression test: `regression_plain_greedy_skips_the_copies_but_picks_the_same_token`.
- Still open (WORKLOAD's file): `Engine::masked` in `bfi-runtime/src/engine/mod.rs` copies the logits once per token.

## Step 5: thread count

Thread sweep on s2 (3 rounds, load 16–72 %): for the 0.6B models, 4, 6 and 8 threads were within the noise of each other, and 16 was usually slower. Bonsai preferred 8–16. There was no consistent winner, so decode and prefill both keep the default (physical cores = 8). Raw data is in the session scratchpad (`ab-s2.txt`).

## End to end

`bfi bench --pp 512 --tg 128` (8 threads) and `llama-bench -p 512 -n 128 -t 8 -r 1`, 3 interleaved rounds per model. Values are tok/s, as the median followed by [all runs].

- `before` is 6731586 (before this work).
- `s4` is 6731586 plus this workstream only.
- `head` is 88afc46: this work plus the KERNELS phase 3 kernels (f0a9346).

Load per round: Q4_K_M 51/54/62 %, Q8_0 64/57/68 %, Bonsai 100/56/80 %.

| model | engine | pp512 | tg128 |
|---|---|---|---|
| Qwen3-0.6B Q4_K_M | bfi before | 64.9 [64.9 66.4 52.1] | 12.6 [12.6 12.8 8.2] |
| | bfi s4 (this work) | 73.0 [90.9 73.0 61.9] | **18.7** [18.7 21.0 16.4] |
| | bfi head | 99.3 [99.3 104.6 68.4] | **18.5** [18.5 21.5 15.9] |
| | llama.cpp | 141.4 [141.4 156.9 127.3] | 14.4 [14.4 20.5 10.7] |
| | ik_llama.cpp | 121.0 [121.0 146.1 110.7] | 14.0 [14.0 18.9 6.7] |
| Qwen3-0.6B Q8_0 | bfi before | 60.1 [60.1 60.7 44.5] | 7.2 [7.2 8.7 6.8] |
| | bfi s4 (this work) | 67.1 [52.3 73.0 67.1] | **10.9** [6.8 14.4 10.9] |
| | bfi head | 74.7 [72.0 86.2 74.7] | **12.2** [9.6 13.2 12.2] |
| | llama.cpp | 63.9 [63.9 96.1 52.4] | 10.0 [10.0 13.3 0.9] |
| | ik_llama.cpp | 131.4 [56.4 136.5 131.4] | 10.4 [10.4 12.8 0.9] |
| Bonsai-1.7B Q1_0 | bfi before | 33.1 [17.5 33.1 33.4] | 6.3 [5.7 7.8 6.3] |
| | bfi s4 (this work) | 39.2 [39.2 39.7 35.7] | **9.8** [7.6 11.5 9.8] |
| | bfi head | 37.6 [37.6 42.1 36.8] | **11.1** [7.8 11.4 11.1] |
| | llama.cpp | 28.5 [20.1 28.8 28.5] | 4.7 [4.7 11.2 3.3] |
| | ik_llama.cpp | 37.8 [38.4 33.7 37.8] | 6.8 [16.8 6.8 4.9] |

Reading it:
- **tg128, this work alone (before → s4):** Q4_K_M 1.48×, Q8_0 1.52×, Bonsai 1.56×. With the KERNELS phase 3 kernels (before → head): 1.47×, 1.71×, 1.76×.
- Inside these rounds bfi's tg128 median is at or above llama.cpp and ik for all three models. Bonsai is still behind ik's best single run (16.8 vs 11.4).
- **This is not proof of parity on a quiet machine.** The references' own tg128 ran far below their quiet baseline numbers: llama.cpp 22.7 / ik 23.0 on Q4_K_M, and 21.7 / 22.2 on Bonsai. llama-bench with `-r 1` times one 128-token run, so a load spike sinks the whole run (Q8_0 round 3: 0.9 tok/s for both). bfi's tokens are timed the same way, so the per-round ratios are as fair as this machine allows. A quiet-machine rerun is the open check.
- pp512 is not this workstream's target. s4 did not regress it (Q4_K_M 64.9 → 73.0); the head numbers include the KERNELS prefill work.

## Tests and checks

- `cargo test -p bfi-core -p bfi-models -p bfi-runtime` (isolated tree, this work on 6731586): 222 passed, 0 failed.
- `cargo test --release -p bfi-core --lib -- team::`: 5 passed (5 repeats), including the race regression.
- `cargo clippy -p bfi-core -p bfi-gguf -p bfi -p bfi-models -- -D warnings`: clean. `--tests --examples` for bfi-core/bfi-models/bfi-runtime: clean.
- `cargo clippy -p bfi-core --target aarch64-unknown-linux-gnu --tests -- -D warnings`: clean.
- `cargo clippy -p bfi-core --target wasm32-unknown-unknown -- -D warnings`, plain and `+simd128`: clean after 744a86c (which cfg-gates `MIN_PAR_ELEMS`).
- `cargo check -p bfi-node`: clean.

## Open

- **Matmul kernel throughput at T = 1** is now most of the token (gate/up, the LM head, Q1_0 at ~3 GB/s). That work is in KERNELS' scope.
- `Engine::masked` copies the logits once per token (WORKLOAD's file).
- q8_0 KV is below the greedy floor. A per-head f32 scale or Q8_1-style sums might recover it; not attempted.
- f16 KV needs a hardware widening path (F16C `vcvtph2ps`) to be worth using on x86.
