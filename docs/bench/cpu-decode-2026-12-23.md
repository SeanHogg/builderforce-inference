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
4. **A persistent spinning team** (`team.rs`, used by `par::for_each_task`) for the decode regions. Its workers spin for 2 ms between regions and then park. While spinning they `yield_now` after every 2048 spins, and so does the owner waiting for a region to finish, so a loaded machine is not starved. Tasks are claimed from one `epoch | index` atomic word. A nested or concurrent caller is refused and falls back to rayon. Oversubscription is avoided by choosing the pool per forward step from one predicate, `par::decode_sized(n_tokens)` (at most `DECODE_MAX_TOKENS = 16` tokens; `Pool::for_tokens` is the only constructor). Every region of a decode, a spec-decode verify batch or a small chunk runs on the team: the gemv, the tiled matmuls and the attention. Longer (prefill) steps run on rayon only. So the two pools never run the same step, and team tasks must not call rayon (documented in `team.rs`). Before 31ab4bf, tile-only matmuls of a 2..=8-token step were on the team (76c9c5e) while that step's attention was on rayon. A task's panic is re-raised on the caller with the task's own payload.
5. **elementwise `map`/`zip_map` only split above 32 Ki elements** (`par::MIN_PAR_ELEMS`). Decode vectors (1–6 Ki) run serially instead of paying a fork-join.
6. **Attention reads the KV cache in place** (`Backend::attention_cached`): no per-token prefix copy. Since 31ab4bf a task is one unit of (K/V head, block of query tokens, chunk of that head's query heads), sized by `attention::Plan`, so a verify batch reads each K/V row once per block instead of once per token. Each row keeps its own causal horizon. The units run on the step's pool.
7. **The LM head goes through gemv** (one region, Q8_K activation once), and `tutil::logit_rows` moves the logits Vec instead of copying a row.

Numerics: the one-token gemv path quantizes the activation with the same quantizer as the multi-token path. It calls the same per-row dot kernel and applies the same float epilogue (store, `+ residual`, `silu(g)·u`) in the same order. What the tests check, in `cpu/gemv_tests.rs`:
- the reference is the multi-token path called directly (`matmul_f32` / `matmul_quant`), not the backend's `matmul`, which would route a one-token call back through gemv;
- every dtype (Q4_K, Q6_K, Q8_0, Q1_0, Q5_K, PQ2_0, F32) is covered in every test: gemv vs that reference, single thread vs parallel, and decode vs the matching row of a prefill;
- `row_gemv` (the GPU host fallback) is checked against a dequantized dot.

At model level, `regression_qwen3_prefill_rows_equal_single_token_decodes_bit_for_bit` (bfi-models) runs a prefill of n tokens and n single-token decodes, with the parallel and the sequential pool. It checks that the logits are identical bit for bit. The KV cache test `a_rewound_cache_overwritten_at_an_offset_equals_one_written_fresh` writes F32/F16/Q8_0 rows at an offset, rewinds, overwrites, and compares the result with a cache written fresh. One behaviour did change: the shared `softmax_row` gives a non-finite score weight 0 and turns a fully masked row into zeros, where the old copy produced NaN. Finite inputs give the same bits as before.

Measured (forward tok/s, `decode_profile <gguf> 64`, interleaved):

| step | Q4_K_M | Q8_0 | Bonsai Q1_0 | runs / load |
|---|---|---|---|---|
| base (6731586) → s1 (fusions, rope table, swiglu/add fused, no clones), quiet round | 17.22 → **21.82** | 11.21 → **14.70** | 7.18 → **9.88** | load 17–31 % |
| base → s3 (+ team, parallel in-place attention, lm_head via gemv), 5 rounds, median | 10.17 → **13.78** | 6.14 → **9.15** | 5.53 → **8.91** | load 17–100 % |
| s2 (s1 + serial attention at short context) | 12.33 | 9.04 | 7.93 | same 5 rounds; **dropped**. The s2 vs s3 gap is within the noise of these rounds, so this is not evidence that serial attention is slower. s3 was kept because it is the simpler single path. |

s3 runs, all values: Q4_K_M base [5.97 15.02 8.30 17.09 10.17], s3 [12.30 23.88 13.07 13.78 14.05]. Q8_0 base [5.47 6.19 7.73 1.05 6.14], s3 [9.15 13.05 10.87 8.39 8.92]. Bonsai base [5.53 4.25 9.86 4.59 7.13], s3 [14.16 5.18 7.50 15.25 8.91]. Loads per round: 89/80/79, 17/79/49, 96/88/17, 82/100/74, 65/66/64.

From the s1 profile: rope went from 2.5 to 0.5 ms/token, swiglu's separate op disappeared, and "outside the backend" went from 3.5 to 1.3–1.5 ms.

**Persistent per-token region (one region for the whole layer): not done.** The team already makes each region start in about one atomic publish. The serial pieces between regions (norms, rope, attention at short context) are each a few µs. A whole-layer region would need barriers inside it that cost about as much as the region starts they replace.

### Bug found and fixed after the measurement: team region race (88afc46)

The golden greedy test panicked in `par::for_each_task` with "each task runs once". The cause: a worker late from a small region could read the next, larger region's `n_tasks` while the claim word still held the small region's epoch. It then claimed an index past the small region's end and ran a task of the new region twice. The fix: the owner closes the old region (`word |= CLOSED`) before changing `n_tasks`/`job`. `regression_a_small_region_followed_by_a_large_one_runs_each_task_once` fails 3/3 without the fix and passes 5/5 with it. The fix is one atomic op per region and does not change the measurements above.

## Step 3: quantized KV cache

- `BFI_KV_TYPE=f32|f16|q8_0` (`crates/bfi-models/src/kv_cache.rs`, default **f32**). `Backend::kv_store` packs rows into the cache: f16, or ggml `block_q8_0` (34 bytes per 32 values). Q8_0 rows go through `BlockQ8_0::quantize`, the same quantizer the activations use, so both share one NaN policy: a non-finite block reads back as NaN. Since cf5a8d8 there is one KV type end to end. `LoadOptions.kvDtype` (`f32|f16|q8_0`) goes into `StateLayout.kv_dtype`, which sets both what the state allocates and what `kv_plan` budgets, so f16/q8_0 buy more CPU context in the same memory. `BFI_KV_TYPE` is parsed in one place (`kv_cache::parse_kv_type`), and an unknown value is reported on stderr and ignored. The resident (GPU) `import_kv` refuses a non-f32 state with an error rather than misreading it. `attention_cached` reads every format in place (`cpu/kv.rs`). For Q8_0, K is dotted as quantized rows through the gemv `Kernel`, and V rows are dequantized one at a time. A head dim that is not a multiple of 32 falls back to f32.
- **GQA-group attention** (`cpu/attention.rs`, s4): one task per (token, KV head) computes the scores of all its query heads from each K row read once, and accumulates each V row once. Before, each query head re-read its K/V rows. When there are fewer (token, KV head) groups than threads (review fix #3, 5bff36a), a group's query heads are split across tasks: `split = threads.div_ceil(groups)`, capped at the group size. The float op order per query head is unchanged. This is covered by a regression test vs the verbatim former loop, with group sizes 1, 2, 3 and 8, and by an `hkv = 2` decode test that splits its groups and checks the bits. On the bench models (8 KV heads, 8 threads) the split does not fire (split = 1). Scores and V rows use per-thread scratch sized to the head dim, so any head width works (`regression_an_f32_head_wider_than_512_attends`, d = 576). The old 512-wide cap is gone.

Decode at depth (`decode_profile <gguf> 32 2048`: 2048-token prompt, then 32 decodes), 3 interleaved rounds, forward tok/s:

| variant | Q4_K_M runs | median | Bonsai Q1_0 runs | median |
|---|---|---|---|---|
| s3 attention (per query head), f32 KV | 4.81 7.89 6.07 | 6.07 | 4.94 2.48 4.37 | 4.37 |
| **s4 GQA-group attention, f32 KV** | 6.87 3.25 7.44 | **6.87** (+13 %, within noise) | 8.13 4.99 5.02 | **5.02** (+15 %, within noise) |
| s4, `BFI_KV_TYPE=q8_0` | 9.16 8.36 7.22 | **8.36** (+22 % over f32; the run ranges overlap) | 5.59 5.53 4.91 | **5.53** (+10 %, within noise) |

Loads per round: 89/88, 66/68, 63/75 %. One earlier interleaved round also had f16: Q4_K_M f16 3.40 vs f32 6.42 and q8_0 6.40 (load 64 %). The f16 cache is slower because widening is a software half conversion per element.

Short-context check (s3 vs s4, `decode_profile 64`, 5 rounds, load 25–99 %): Q4_K_M 21.94 → 24.82, Q8_0 15.44 → 13.85, Bonsai 11.08 → 11.29 (medians). That is inside the noise, as expected: at ~70 tokens attention is a small part of the token time.

**Golden greedy** (`BFI_GOLDEN_GGUF=Qwen3-0.6B-Q4_K_M cargo test --release -p bfi-runtime --test golden_greedy -- --ignored`, at 88afc46; floor ≥ 8/20 identical and mean common prefix ≥ 20):

| KV | identical | mean common prefix | floor |
|---|---|---|---|
| f32 (default) | 8/20 | 25.45 | ✓ (same as the kernels' f0a9346 number) |
| f16 | 8/20 | 25.40 | ✓ |
| q8_0 | 4/20 | 18.15 | ✗ |

At cf5a8d8 (after the review fixes, same test): **f32 8/20, 25.45 ✓** (unchanged), q8_0 5/20, 19.55.

**Is q8_0's miss a format loss or a bfi bug?** To check, llama.cpp b13628 was run on the same 20 prompts with a q8_0 cache: `llama-server -t 8 -c 2048 -np 1 -fa on -ctk q8_0 -ctv q8_0`, captured by the fixture's own `capture.mjs`. Each comparison is greedy, 48 tokens:

| A | B | identical | mean common prefix |
|---|---|---|---|
| llama.cpp f16 KV (the committed fixture) | llama.cpp q8_0 KV | 6/20 | 19.75 |
| llama.cpp q8_0 KV | bfi q8_0 KV | 7/20 | 24.00 |
| llama.cpp q8_0 KV | bfi f32 KV | 5/20 | 21.10 |
| llama.cpp f16 KV (fixture) | bfi f32 KV | 8/20 | 25.45 |

llama.cpp's own q8_0 cache misses the floor against its own f16 run, by about as much as bfi's q8_0 does (6/20, 19.75 vs 5/20, 19.55). bfi q8_0 agrees with llama.cpp q8_0 better (7/20, 24.00) than with llama.cpp f16. So the loss comes from the q8_0 format; it is not a bfi bug. The server log at this verbosity does not echo the cache type. The flags are recorded above, and the outputs differ from the f16 fixture, as they should.

Decision: **f32 stays the default**, so numerics are exact and "prefill of n == n decodes" holds. f16 meets the floor but is slower on this CPU (no hardware half widening in the loop). q8_0 is the fastest at depth (the medians are higher, but the run ranges overlap). It misses the greedy floor, as llama.cpp's q8_0 cache does, so it stays **opt-in** (`BFI_KV_TYPE=q8_0`) for long contexts where memory and bandwidth matter more than exact agreement. A second reason to keep it opt-in: the prefix cache (`bfi-prefix`) clones KV caches whole.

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
- pp512 is not this workstream's target. These rounds show no pp512 regression from s4 (Q4_K_M median 64.9 → 73.0), but at this load that is consistent with "no change", not proof of one. The head numbers include the KERNELS prefill work.

## Tests and checks

- `cargo test -p bfi-core -p bfi-models -p bfi-runtime` (isolated tree, this work on 6731586): 222 passed, 0 failed.
- `cargo test --release -p bfi-core --lib -- team::`: 5 passed (5 repeats), including the race regression.
- `cargo clippy -p bfi-core -p bfi-gguf -p bfi -p bfi-models -- -D warnings`: clean. `--tests --examples` for bfi-core/bfi-models/bfi-runtime: clean.
- `cargo clippy -p bfi-core --target aarch64-unknown-linux-gnu --tests -- -D warnings`: clean.
- `cargo clippy -p bfi-core --target wasm32-unknown-unknown -- -D warnings`, plain and `+simd128`: clean after 744a86c (which cfg-gates `MIN_PAR_ELEMS`).
- `cargo check -p bfi-node`: clean.

After the review fixes (5bff36a, 10b4c60, cf5a8d8):
- `cargo test -p bfi-core -p bfi-models -p bfi-runtime -p bfi-engine -p bfi-prefix` (isolated tree): 320 passed, 0 failed.
- `cargo clippy -p bfi-core -p bfi-gguf -p bfi -p bfi-models -p bfi-runtime -- -D warnings`: clean. `--tests --examples` for bfi-core/bfi-models/bfi-runtime: clean. `cargo check --workspace --tests`: clean.
- `cargo clippy -p bfi-core --target aarch64-unknown-linux-gnu --tests -- -D warnings`: clean. CI "CPU kernels (aarch64)" passed on 5bff36a/10b4c60/cf5a8d8.
- `cargo clippy -p bfi-core --target wasm32-unknown-unknown -- -D warnings`, plain and `+simd128`: clean.
- `cargo check -p bfi-node` (at 4fe17e6): clean.
- Golden greedy at cf5a8d8, default (f32) KV: 8/20, 25.45 ✓.

## Review fixes: decode A/B

`decode_profile <gguf> 64`, `prof-r0` (daec64b, before the review fixes) vs `prof-r1` (cf5a8d8), 5 interleaved rounds, forward tok/s:

| model | r0 runs | r0 median | r1 runs | r1 median |
|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 19.50 19.26 21.99 18.50 16.16 | 19.26 | 19.54 23.68 18.99 22.64 22.54 | 22.54 |
| Qwen3-0.6B Q8_0 | 13.43 12.34 14.63 11.90 11.34 | 12.34 | 12.81 16.56 13.47 15.39 14.17 | 14.17 |
| Bonsai-1.7B Q1_0 | 11.63 12.71 12.33 10.34 9.11 | 11.63 | 10.89 12.33 11.85 10.57 7.12 | 10.89 |

The load per round was 48–96 % (Bonsai's last round was at 96 %). The ranges overlap for all three models, so none of these differences is established. The Qwen3 medians are higher. Bonsai is lower in 4 of 5 paired rounds, by 0.4–2 tok/s; that could be the spin-loop yield on its longer per-token regions or the load, and a quiet rerun is needed to tell. The GQA split (#3) does not fire on these models, so any difference comes from the team's yield / rayon-for-prefill split (#2) and the other review changes.

Prefill check (`bfi bench --pp 512 --tg 128`, `bfi-r0` vs `bfi-r1`, 3 interleaved rounds, load 55–99 %). r1 also contains KERNELS' ac8f113 (group thresholds).

| model | r0 pp512 | r1 pp512 | r0 tg128 | r1 tg128 |
|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 60.72 79.61 86.13 (79.61) | 91.65 81.78 90.78 (90.78) | 17.66 18.31 19.79 | 14.46 18.58 19.66 |
| Qwen3-0.6B Q8_0 | 50.52 48.67 67.35 (50.52) | 59.86 76.02 45.71 (59.86) | 9.17 13.14 11.97 | 10.75 12.24 12.38 |
| Bonsai-1.7B Q1_0 | 36.88 34.15 39.56 (36.88) | 21.15 32.66 15.30 (21.15) | 7.23 8.22 12.03 | 8.71 7.99 8.37 |

The Bonsai pp512 drop was checked with a three-way rerun that added `bfi-r05` (489b1da = r0 + 5bff36a only, without ac8f113 or the later commits). It ran 3 rounds at load 66–100 %:
- r0: 34.35, 33.83, 27.48 (median 33.83)
- r05: 24.87, 33.91, 38.23 (median 33.91)
- r1: 31.57, 34.36, 35.79 (median 34.36)

The medians match, so the first set's Bonsai drop was load, not a regression from moving prefill regions to rayon.

## Re-review fixes (31ab4bf, 81dbad6)

What changed:
- **One pool predicate** (`par::decode_sized`, `Pool::for_tokens`). The gemv, the tiled matmuls (`qmatmul.rs`) and the attention take their pool from it. A source-scan test asserts that every `par::for_each_task` call outside `par.rs` builds its pool with `Pool::for_tokens`.
- **qmatmul task rows** come from `par::task_len_for`, rounded to `GROUP_ROWS`, so the duplicated `TASKS_PER_THREAD` is gone.
- **Attention units** (`attention::Plan`) batch a verify's query tokens per K/V head. F16 keys are dequantized once per unit into per-thread scratch, then dotted with `dot_f32`. That gives the same bits as `dequant_dot` (bit-exact test).
- **Past one token, `matmul_swiglu` / `matmul_add` run one fused tiled region** (`qmatmul::matmul_tiled_fused`). Its epilogue is applied per task, and the bits match the composed path (test over Q4_K/Q4_K, Q4_K/Q6_K, Q8_0/Q8_0, Q1_0/Q1_0 and Q8_0/Q4_K at t = 2, 5, 9 and 40).
- **The fit** (`bfi-runtime/src/fit.rs`) sizes the KV cache as `layers × 2 × ctx × kv_cache::row_bytes(dtype, hkv, d)` in the load's KV type. `RECURRENT_STATE_BYTES` and `ACTIVATION_BYTES` are named constants. `crates/bfi/src/fit.rs` only prints the breakdown and has no second sizing.

Hot-spot measurements. These ran on rayon's default pool: 16 threads, the logical cores. The bfi-core test binary does not call `par::init_global_pool`, so it ignores `BFI_THREADS=8`; the next section measures at the engine's 8 instead.

`matmul_swiglu`, 4B FFN shape (Q4_K, [9728, 2560]), fused vs composed, interleaved in one process (ignored test `time_fused_vs_composed_swiglu`), medians:

| t | fused | composed |
|---|---|---|
| 2 | 5144 µs | 9739 µs |
| 5 | 8446 µs | 9495 µs |
| 8 | 11831 µs | 14309 µs |

Attention microbench, Qwen3-4B shape (32 query heads over 8 K/V heads of 128). It is the ignored test `time_decode_attention`, run on two bfi-core test binaries: old = 25dfd57, new = 31ab4bf. Each round runs one binary after the other. Medians are in µs; r1 and r2 are rounds. Selected rows:

| context, KV | tq | old r1 | new r1 | new r2 |
|---|---|---|---|---|
| 70, f32 | 1 | 263 | 86 | 79 |
| 70, f32 | 5 | 3833 | 357 | 277 |
| 70, f16 | 5 | 7163 | 1149 | 937 |
| 512, f32 | 5 | 1531 | 2519 | 1894 |
| 512, f32 | 8 | 2459 | 4602 | 3029 |
| 512, f16 | 8 | 46722 | 8286 | 7434 |
| 512, q8_0 | 5 | 5281 | 2625 | 2473 |
| 4096, f32 | 1 | 9844 | 7190 | 6665 |
| 4096, f32 | 5 | 110130 | 15621 | 17496 |
| 4096, f16 | 8 | 321540 | 97699 | 55285 |
| 4096, q8_0 | 1 | 5313 | 15776 | 5692 |

- The new t=5 verify costs 2.2–2.6× its t=1 at 4096 and 3.5–4.2× at 70. Before, it cost 11× and 15×, because the old path ran t>1 on rayon with one task per token and K/V head, and every token re-read the head's K/V rows.
- The 4096 q8_0 t=1 outlier in new r1 is not in r2.
- **512 f32 at t=5/8 is slower in both new rounds (1.2–1.9×).** The plan makes one unit per thread there, against the old path's one task per (token, K/V head). A single slow thread then sets the step's time. The next section fixes this.

`verify_profile` on the 4B (prompt 64, `vp-vb` = 25dfd57 vs `vp-vn` = 31ab4bf, 5 interleaved reps, load 75–99 %). Medians in ms, old → new:

| t | forward_each | attention_cached | matmul_swiglu |
|---|---|---|---|
| 1 | 349 → 348 | 7.5 → 9.4 | — |
| 2 | — | 44.3 → 45.7 | 190.6 → 189.5 |
| 5 | 839 → 935 | 58.8 → 74.3 | 354.7 → 379.1 |
| 8 | 1106 → 1039 | — | — |

The ranges overlap at every t: at 75–99 % load the in-model phases do not resolve the microbench differences. The per-op microbenches above are the evidence. A quiet rerun of `verify_profile` is needed before an end-to-end claim.

Checks (on 81dbad6, `git archive` tree):
- `cargo test -p bfi-core --lib`: 109 passed, 0 failed, 1 ignored. bfi-models and bfi-runtime lib and integration suites: all ok. `-p bfi-models --features webgpu` import_kv test: ok.
- `cargo clippy -p bfi-core -p bfi-gguf -p bfi -p bfi-models -p bfi-runtime -- -D warnings`: clean. `--tests --examples` for bfi-core/bfi-models/bfi-runtime: clean.
- `cargo clippy -p bfi-core --target aarch64-unknown-linux-gnu --tests -- -D warnings`: clean.
- `cargo clippy -p bfi-core --target wasm32-unknown-unknown -- -D warnings`, plain and `+simd128`: clean.
- `cargo check -p bfi-node`: clean. `cargo check --workspace --tests`: clean.

## Second re-review fixes (148b66a, 9eae2bd)

**Attention: the short-context F32 regression (148b66a).** There were two causes.
1. **The unit loop was slower per row than the former `attend_rows`.** Running single-piece units through a verbatim copy of `attend_rows` brought ctx 512, t=1 back to the old time (old 447, unit loop 547, copy 446 µs). The F32 key loop called `Kernel::dot` per (key, row), with the kernel `match` inside the loop. The former small function let the compiler hoist that match; the larger unit function did not. F32 keys now get a loop of their own: `dot_f32(row, q)` on the row in place, the same call and argument order the F32 kernel ends in, so the bits are unchanged. Keys are walked in runs that share their first seeing row, with no per-key search.
2. **One unit per thread at t>1.** F32 K/V, which are read in place, are now cut into `IN_PLACE_UNITS_PER_THREAD = 4` units a thread by making the token blocks finer. F16 and packed V keep one block, because re-reading them means dequantizing again (measured: 4 a thread made an F16 verify 1.4-2.3x slower than one block). A decode (t=1) is unchanged.

The bits are unchanged: every existing bit-exact test passes. `regression_a_short_f32_verify_has_slack_units_and_keeps_the_bits` asserts at least 2 units a thread for t = 5 and 8, the same plan for a decode, and the reference bits on an 8-thread pool from a split plan.

The measurement used `time_decode_attention` (Qwen3-4B shape: 32 query heads over 8 K/V heads of 128), now driven by `BFI_ATT_N/DT/TQ`.
- Binaries: old = 25dfd57 with the same timing test patched in; new = 148b66a's code.
- Pool: `RAYON_NUM_THREADS=8`, the physical cores, which is the engine's pool.
- Rounds: 6. Within a round the two binaries run back to back per cell, and the order reverses on even rounds.
- Load: 6.7–100 %. Round 3 ran at 100 %.
- Each cell is a median of 5 samples of about 50 ms each.

| context, KV | t | old (µs) | new (µs) | median per-round new/old | rounds new < old |
|---|---|---|---|---|---|
| 70, f32 | 1 | 58 | 55 | 0.94 | 4/6 |
| 70, f32 | 5 | 381 | 210 | 0.57 | 6/6 |
| 70, f32 | 8 | 691 | 499 | 0.68 | 6/6 |
| 70, f16 | 1 | 1025 | 389 | 0.36 | 6/6 |
| 70, f16 | 5 | 4998 | 668 | 0.13 | 6/6 |
| 70, f16 | 8 | 6670 | 921 | 0.13 | 6/6 |
| 512, f32 | 1 | 314 | 345 | 0.95 | 4/6 |
| 512, f32 | 5 | 1689 | 1478 | 0.90 | 4/6 |
| 512, f32 | 8 | 2286 | 2443 | 0.94 | 3/6 |
| 512, f16 | 1 | 7354 | 3470 | 0.45 | 6/6 |
| 512, f16 | 5 | 35607 | 4936 | 0.15 | 6/6 |
| 512, f16 | 8 | 53740 | 5108 | 0.10 | 6/6 |
| 4096, f32 | 1 | 3997 | 4256 | 1.05 | 2/6 |
| 4096, f32 | 5 | 21866 | 14160 | 0.64 | 6/6 |
| 4096, f32 | 8 | 32297 | 19891 | 0.61 | 6/6 |
| 4096, f16 | 1 | 46966 | 21705 | 0.43 | 6/6 |
| 4096, f16 | 5 | 259152 | 29463 | 0.11 | 6/6 |
| 4096, f16 | 8 | 425884 | 40120 | 0.09 | 6/6 |

- **4096 f32 t=1, the one cell above 1.00, was rerun alone.** At 12 rounds and load 5.8–19.8 %, old was 3942 and new 3917 µs (median ratio 0.99), and new was faster in 8 of 12 rounds. Its per-round spread (3557–4366 µs) is wider than the 5 % in the first table.
- **On rayon's default 16-thread pool** (two earlier 5-round runs, always old first, load up to 100 %), f32 t=1 measured 1.09 at context 70 and 1.07 at 4096. Run alone on one thread, new is not slower: context 70 is about 164 vs 178 µs, and 4096 is 12.9 vs 13.4 ms. The engine runs 8 threads, not 16.
- Raw data is in the session scratchpad: `att-ab16.txt` and `att-ab17.txt`, summarized by `att-pair.mjs`.

**Splits, by moving code only (9eae2bd):**
- `cpu/matmul.rs` → its tests moved to `cpu/matmul_tests.rs`. Now 184 + 216 lines.
- `bfi-models/src/lib_tests.rs` → the qwen35 tests moved to `lib_qwen35_tests.rs`. Now 352 + 80.
- `qwen3.rs` → `parse_config` and the layer checks moved to `qwen3/config.rs`. Now 351 + 79.
- `gpu.rs` → the device probes moved to `gpu_probe.rs`. Now 290 + 177. It compiles with `--features vulkan`.
- `bfi-runtime/src/fit.rs` → its tests moved to `fit/tests.rs`. Now 305 + 362; the tests are byte-identical once dedented.

**Duplicates (9eae2bd).** Scope: every file touched by 5bff36a, 10b4c60, cf5a8d8, 31ab4bf, 81dbad6 and 56e63cd. Hand count of function names defined in 2+ of those files, then each group read. Trait-method impls, per-arch configs and the two test toys (different rules) are excluded.

Before (5bff36a^): 6 groups.
1. `last_dim`: qwen3.rs and qwen35.
2. `check_in_out`: qwen3.rs and qwen35.
3. `arch_usize`: qwen3.rs and qwen35.
4. `load_weight`: qwen3.rs and qwen35. The qwen35 copy lacked the 1-D widening to F32.
5. `last_row`: qwen3.rs and qwen35/mod.rs.
6. The layer-kind reading: bfi-runtime fit.rs (`layer_is_recurrent` / `parse_layer_types` / `layer_kind_from_str` / `default_is_recurrent`) and qwen35/load.rs (`parse_layer_kinds` / `is_*_kind` / `default_is_recurrent`).

After: 0 groups. Each now has one owner:
- `bfi-models/src/weights.rs` holds `load_weight`, `weight_from_bytes`, `check_in_out`, `last_dim` and `arch_usize`.
- `tutil::last_row`.
- `bfi_models::layer_kinds::recurrent_layers` is called by the qwen35 load and by the fit. The 3+1 rule stays in qwen35 and is called from there.

Behaviour change: a qwen35 1-D quantized tensor is now widened to F32, as qwen3 does (`regression_a_1d_quantized_tensor_is_widened_to_f32_for_every_loader`).

Checks (working tree at 9eae2bd):
- `cargo test -p bfi-core -p bfi-models -p bfi-runtime`: 110 + 2, 43 and 115 passed, 0 failed, plus the integration suites.
- Builds:
  - `cargo check -p bfi-models --features webgpu --tests`: clean.
  - `cargo check -p bfi-core --features vulkan --tests`: clean.
  - `cargo check -p bfi-node`: clean.
- Clippy:
  - `cargo clippy -p bfi-core -p bfi-gguf -p bfi -p bfi-models -p bfi-runtime -- -D warnings`: clean. `--tests --examples` for bfi-core/bfi-models/bfi-runtime: clean.
  - aarch64 `-p bfi-core --tests`: clean.
  - wasm32 plain and `+simd128`: clean.

## Third re-review fixes (0654d23, 1538cab)

**One pool per region (0654d23).** Some regions inside a decode-sized step still forked on rayon. These were `quantize_rows_into` (via `simd::act`), the three `matmul_f32` regions (rows, columns, `transpose_into`), and the elementwise `par::map` / `par::zip_map` from 32 Ki elements up. They now take `par::Pool::for_tokens(n)` from their own token count. That is the team for a decode-sized step and rayon for a prefill. The work is elementwise or row-disjoint, so the bits do not change.
- `regression_every_region_picks_its_pool_from_its_token_count` scans `src/` for every `par::{for_each_task, for_each_chunk_indexed, map, zip_map}` call. It checks that each call's first argument is `par::Pool::for_tokens(<a token count>)`, not just that the call starts with the prefix. It needs at least 10 call sites.
- `the_token_count_check_refuses_other_arguments` tests the checker itself.

**Nits.**
- `Plan::new` sized the score budget from `reps × tk` even after a head split. It now uses the unit's own rows (`regression_the_score_budget_is_sized_from_a_units_own_rows`).
- `matmul_int` allocated the swiglu second output on every call. It now uses thread-local scratch, as the packed path does.

**`cargo clippy -p bfi-core --features vulkan --all-targets -- -D warnings`** went from 14 errors to clean. The fixes are `div_ceil`, `is_multiple_of`, tail expressions in place of needless `return`s, and the nested `if`s in the gemm kernels collapsed with `&&`, which the CubeCL macros support.

**One decoder pass (1538cab, then the fourth re-review).**
- `Model::forward` is required, so an architecture cannot compile without one. A decoder architecture's is one line, `decoder::forward_last(self, …)`.
- `Model::forward_each` defaults to one batched pass over `Model::decoder()`, a `Decoder` (`hidden` + `head`). A model without a decoder keeps the per-token loop.
- `decoder::embed_step` owns the step checks and the token embedding, with the error text unchanged. `decoder::norm_head` owns the output norm and the lm_head.
- `dense.rs` owns the parts of a layer that qwen3 and qwen35 share:
  - `DenseWeights::load` / `check`: the norms and projections, with `LayerDims` and `check_qk_norm`.
  - `LayerDims::full_attention`: split into heads, Q/K RMSNorm, the architecture's RoPE passed in as a closure (`rope` or `rope_multi`), two `kv_store`s, `attention_cached`, and the heads joined back.
  - `DenseWeights::ffn`: the SwiGLU tail.

  Each is the same op sequence the two copies ran, so the bits are unchanged.
- **Load order:** qwen3 now loads the shared weights before `attn_q_norm` / `attn_k_norm`. When several tensors are missing, the error names a shared one first. `regression_a_layer_names_its_shared_weights_before_its_qk_norms` pins this.
- Existing tests are unchanged and pass. New tests are in `decoder_tests.rs`, `dense.rs` and `qwen3/tests.rs`.

**End to end at 8 threads.** `verify_profile` on Qwen3-4B Q4_K_M: `forward_each` over a 64-token prompt. old = 25dfd57, new = 1538cab.
- The harness calls `bfi_core::init_global_pool()` and prints `threads 8, simd Avx2Fma`, so the 8 threads took effect.
- Medians are true medians: the mean of the two middle values for an even count.
- Run 1: 4 rounds × 6 reps, load 9.8–14.7 %, old then new in each round.

| t | old (ms) | new (ms) | new/old | rounds new < old |
|---|---|---|---|---|
| 1 | 200.1 | 202.3 | 1.01 | 2/4 |
| 2 | 258.4 | 222.6 | 0.86 | 4/4 |
| 4 | 307.2 | 266.3 | 0.87 | 4/4 |
| 5 | 343.4 | 298.1 | 0.87 | 4/4 |
| 8 | 461.7 | 403.7 | 0.87 | 4/4 |

- **Per op at t=2–8,** attention drops by 41–49 % and `matmul_swiglu` by 16–20 %.
- **t=1 is not faster; it is within about 1–2 % of old in both directions.** Three more t=1-only runs at 12 reps:

| run | order | rounds | load % | old forward (ms) | new forward (ms) | new/old | rounds new < old | attention_cached old → new (ms) |
|---|---|---|---|---|---|---|---|---|
| 2 | old first | 8 | 8.9–12.4 | 185.6 | 183.1 | 0.99 | 6/8 | 2.81 → 2.88 |
| 3 | alternated | 10 | 8.3–13.6 | 176.8 | 180.7 | 1.02 | 2/10 | 2.69 → 2.86 |
| 4 | rotated over 5 builds | 10 | 8.0–11.4 | 179.0 | 181.0 | 1.01 | 5/10 | 2.74 → 2.76 |

- **Run 4 timed 25dfd57, 31ab4bf, 148b66a, 0654d23 and 1538cab together.** forward was 179.0, 181.0, 183.4, 180.6 and 181.0 ms.
  - 0654d23 and 1538cab have byte-identical bfi-core. Their `attention_cached` still differs by 6.5 % (2.94 vs 2.76 ms), so this harness cannot resolve a 1–2 % per-op difference between two builds.
  - The t=1 matmul code is unchanged since 25dfd57. The gemv diff is one added accessor and the pool predicate. At t=1, `quantize_rows_into` has one chunk and runs inline on both pools.
  - **Stated as measured, not as parity:** at t=1, new is about 1 % slower on forward (runs 1, 3, 4) and 1 % faster in run 2. `attention_cached` at t=1 is 0.7–6 % slower in runs 2–4.
  - No change was found to cause this, so it stays open below.

**Fused vs composed swiglu at 8 threads** (`time_fused_vs_composed_swiglu`, `RAYON_NUM_THREADS=8`, release, 3 runs, load 8.4–15 %; median µs, fused / composed):

| t | run 1 | run 2 | run 3 |
|---|---|---|---|
| 2 | 1614 / 2871 | 1574 / 3311 | 1526 / 2695 |
| 5 | 2961 / 3401 | 2755 / 3244 | 2818 / 3747 |
| 8 | 4497 / 5265 | 4590 / 5245 | 4468 / 5320 |

**Duplicates.** Scope: every file touched from 5bff36a to HEAD. This is a hand count of function names defined in 2+ of those files, after which each group was read.
- Groups that are gone:
  - `head`, and the `forward` / `forward_each` bodies: `decoder::forward_last` / `forward_rows` / `norm_head`.
  - The `hidden` prologue: `decoder::embed_step`.
  - The dense layer checks and weight loading (`checked` in `qwen3/config.rs` and `qwen35/load.rs`): `dense::DenseWeights`.
  - The full-attention block (qwen3 and qwen35's `Full` arm) and the FFN tail: `LayerDims::full_attention` and `DenseWeights::ffn`.
- What still shares a name:
  - Trait impls (`n_layer` and the like, `hidden`/`head`, and each decoder model's one-line `forward`).
  - Per-architecture configs whose bodies differ (`parse_config`, `checked`).
  - Layered delegations in bfi-core (`Backend` methods calling their module's function).
  - Per-target SIMD.
- **Result: 0 duplicate groups.**

Checks at the fourth re-review fixes:
- Tests: `cargo test -p bfi-core -p bfi-models -p bfi-runtime -p bfi-engine` all pass. That is bfi-core 112 (2 ignored), its `threads` suite 2, bfi-runtime 42, bfi-models 54 and bfi-engine 115, plus the integration suites.
- Clippy with `-D warnings`, all clean:
  - `cargo clippy --workspace --all-targets`
  - `-p bfi-models --features webgpu --all-targets`
  - `-p bfi-engine --all-targets`
  - `-p bfi-core --features vulkan --all-targets`
  - aarch64 `--tests`, and wasm32 plain and `+simd128` (`-p bfi-core -p bfi-gguf -p bfi-models`)
- `cargo check -p bfi-node`: clean.
- The bfi-core webgpu tests `resident_matches_cpu_qwen3_prompt_then_decode_f32_kv` and `small_binding_shrinks_prefill_chunk_not_results` fail on this machine's GPU with prompt logits rel err 0.00689, over their tolerance.
- They fail identically at 5bff36a, 25dfd57, f814176 and 6583583, so they predate this workstream.
- **Fixed later the same day in d6eb236; the GPU was not at fault.** Since b3ad2ae the CPU's Q1_0 kernels multiply a Q8_0 copy of the activations, while the GPU multiplies them as f32. The tests compared the two. They now compare with the CPU on f32 activations: prompt rel err 9.6e-7 (f32 KV) and 1.2e-4 (f16 KV), tolerances unchanged.

## Fourth re-review: t=1 attention (e785847) and the bf-teach split (7df029b)

**t=1 attention.** At a decode the plan already has the old units: one K/V head and all its query heads each, one per thread. Three changes leave the bits unchanged; the bit-exact tests pass, and `regression_prefetching_ahead_stays_in_bounds_and_keeps_a_decodes_bits` is new.
- **Prefetch 4 keys ahead.** One F32 K/V head's consecutive key rows are `hkv × d × 4` bytes apart: 4 KiB for 8 heads of 128, a new page per key. The hardware prefetcher does not cross pages. The K and V rows `PREFETCH_KEYS = 4` keys ahead are now hinted into L1, for units that see `PREFETCH_MIN_KEYS = 1024` keys or more.
  - Distance 4, 8 and 16 at ctx 4096 measured 0.80, 0.83 and 0.82× the time without.
  - At ctx 70 and 512 the rows stay cached and the hint gained nothing, hence the floor.
  - The `PREFETCH_MIN_KEYS` threshold is evaluated once per unit; evaluating it per key cost 2–5 % on short F32 verify steps. The `if prefetch` branch and the `s + PREFETCH_KEYS >= end` check still run on every key.
  - The hint has an effect only on x86_64 (`_mm_prefetch`); on aarch64 and wasm `prefetch_ahead` is a no-op.
  - Keys read through `keys.dot` (not whole-row dequantized; the `(_, None)` arm) prefetch V but not K. That path was never timed with the hint, so it was left out rather than added unmeasured. Whole-row dequantized keys, F16 included, do prefetch K.
- **A decode's pieces are already in unit order, and each is its own unit.** They run as the tasks' units without the sort and group pass.
- **A one-piece unit (every unit of a decode) accumulates V into its own slice.** It no longer builds a `flat_map` over pieces for every key. Gathering the rows into a `Vec` per unit instead was tried and measured 1.04× at ctx 70 and 1.10× on short verify steps, so multi-piece units keep the per-key walk.
- **Tried and dropped: more units per thread at t=1** (splitting each group's query heads). 2 or 4 units a thread measured 1.1–1.9× slower at every context, because the K/V re-reads cost more than the balance gains.

**Microbench.**
- Setup: `time_decode_attention` at tq=1, Qwen3-4B shape, `RAYON_NUM_THREADS=8`.
- Builds: old = 25dfd57 with the timing test patched in; new = e785847.
- 10 rounds with the order reversed on even rounds; load 6.5–19.8 %.
- A sign test across rounds gives the one-sided p-values: 8/10 ≈ 0.055, 9/10 ≈ 0.011, 10/10 ≈ 0.001.

| context, KV | old (µs) | new (µs) | median per-round new/old | rounds new ≤ old |
|---|---|---|---|---|
| 70, f32 | 45 | 41 | 0.93 | 8/10 |
| 70, f16 | 886 | 361 | 0.41 | 10/10 |
| 512, f32 | 292 | 269 | 0.91 | 9/10 |
| 512, f16 | 6433 | 2578 | 0.41 | 10/10 |
| 4096, f32 | 3876 | 3087 | 0.78 | 10/10 |
| 4096, f16 | 46531 | 18806 | 0.40 | 10/10 |

- The same run on 148b66a's code (the baseline before these changes) was 4/10 at 512 f32 and 5/10 at 4096 f32.
- **Verify steps did not regress.** Against the previous HEAD at tq = 5 and 8, ctx 70 and 512, F32, over 10 rounds, the per-round ratio was 0.98–0.99, with new ≤ head in 5–8 of 10 rounds.
- **The noise floor.** Two builds of identical attention code (148b66a and the previous HEAD) differ by up to ±6 % per cell over 6 rounds.

**In the model: build or attention?** The first in-model run (25dfd57 vs e785847, 8 rounds) had forward 183.9 → 190.0 ms, with new ≤ old in 2/8 rounds. The matmuls, whose code is unchanged, were 3.6–4.2 % slower too (`matmul_swiglu` 68.65 → 71.11, `matmul_add` 61.65 → 64.25). Only the attention microbench kernels were faster. To tell a build or code-layout effect from an attention one, three builds were timed together:
- **A** = 25dfd57.
- **B** = e785847.
- **C** = e785847 with only `crates/bfi-core/src/cpu/attention.rs` reverted to its 25dfd57 content.

Each build is a `git archive` export with its own target dir. All runs are `verify_profile` at t=1 on Qwen3-4B Q4_K_M, F32 KV at ctx 65, 8 threads, 12 reps per run, with the order rotated each round. The ratios below are per-round medians against A, with the count of rounds at or below A.
- Run 2 also timed:
  - **D**: B with the prefetch compiled out (`let prefetch = false`). The hint never fires below 1024 keys anyway.
  - **BAL** and **CAL**: B and C built with `-C llvm-args=-align-loops=64`.
- Run 4 also timed **E**: B with each key loop written twice, so a unit that does not prefetch has no per-key branch.

| run | rounds | load % | forward A (ms) | B/A | C/A | B/C | `attention_cached` B/A | `attention_cached` C/A | `attention_cached` B/C | others |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 7.9–13.0 | 181.89 | 1.024, 4/9 | 0.994, 5/9 | 1.026, 2/9 | 1.019, 3/9 | 1.026, 4/9 | 1.032, 2/9 | |
| 2 | 12 | 8.1–12.1 | 180.13 | 1.001, 6/12 | 1.009, 4/12 | 1.003, 5/12 | 1.034, 3/12 | 1.028, 4/12 | 1.005, 5/12 | D/A: forward 1.010, 3/12; attention 0.990, 7/12. BAL/CAL forward 1.012, 4/12 |
| 3 | 12 | 9.0–21.6 | 185.47 | 1.000, 6/12 | 1.001, 6/12 | 1.019, 3/12 | 1.020, 4/12 | 0.993, 7/12 | 1.041, 3/12 | |
| 4 | 12 | 8.0–17.3 | 182.84 | 0.985, 8/12 | 0.992, 7/12 | 0.996, 7/12 | 0.987, 8/12 | 0.975, 9/12 | 1.001, 6/12 | E/A: forward 0.984, 7/12; attention 0.999, 6/12 |
| pooled | 45 | | | **0.996, 24/45** | **1.002, 22/45** | **1.009, 17/45** | **1.017, 18/45** | **0.992, 24/45** | **1.017, 16/45** | |

**What the runs show:**
- **No forward gap is resolvable over 45 rounds** (B/A 0.996, 24/45). The earlier 3 % sits within build/layout spread: per-run forward B/A ranged 0.985–1.024, and C/A ranged 0.992–1.009. C has 25dfd57's attention code and pools at 1.002, 22/45. The earlier 3 % (2/8) result did not reproduce.
- **The `attention_cached` op leans slower in B.** The per-round medians are 1.017 against A (18/45, one-sided sign-test p ≈ 0.12) and 1.017 against C (16/45, p ≈ 0.04). That is about 0.05 ms of a 182 ms token.
  - This is one of several comparisons made (C, D, E, BAL/CAL), so p ≈ 0.04 is not significant once multiple comparisons are accounted for.
  - It sits inside the ±6.5 % spread that two builds of identical bfi-core code showed on this op (third re-review).
  - C, whose attention code equals A's, ranged from 0.975 to 1.028 against A across the runs.
  - The microbench, which times the kernel alone with warm caches, has e785847 at 0.93× at ctx 70 F32.
- **Removing the per-key `prefetch` branch (E) did not help:** attention 0.999 against A, where B was at 0.987 in the same run. The change was not kept. D (the hint compiled out) had attention 0.990 against A in run 2. E removes the same per-key branch, and that 0.990 did not carry over to E in run 4.
- **Loop alignment (BAL/CAL) did not separate B from C either:** forward 1.012, 4/12.

**bf-teach.** `engine.rs` was 486 lines. Moving code only, replay went to `engine/replay.rs` (199 lines), and `locate` / `window_for` / `Located` to `engine/replay/locate.rs` (42). `engine.rs` is now 265. The bf-teach tests are unchanged and pass: 23 + 2.

Checks at e785847:
- `cargo test -p bfi-core -p bfi-models -p bfi-runtime -p bfi-engine -p bf-teach`: all pass. That is bfi-core 113, bfi-models 55, bfi-runtime 42, bfi-engine 115 and bf-teach 23, plus the small suites.
- Clippy with `-D warnings`, all clean:
  - `cargo clippy --workspace --all-targets`
  - bfi-core vulkan `--all-targets`
  - bfi-models webgpu `--all-targets`
  - aarch64 `--tests`, and wasm32 plain and `+simd128`
- `cargo check -p bfi-node`: clean.

## Open

- **The `attention_cached` op at t=1 in the model** leans about 1.7 % slower in e785847 than in 25dfd57 (18/45 rounds, p ≈ 0.12) or C (16/45, p ≈ 0.04). That is one of several comparisons (C, D, E, BAL/CAL), so it is not significant once multiple comparisons are accounted for, and it sits inside the op's identical-code spread. The forward pass is not slower: 24/45 rounds, median 0.996. No cause was found. Removing the per-key prefetch branch did not change it.
- **Matmul kernel throughput at T = 1** is now most of the token (gate/up, the LM head, Q1_0 at ~3 GB/s). That work is in KERNELS' scope.
- `Engine::masked` copies the logits once per token (WORKLOAD's file).
- q8_0 KV is below the greedy floor, as llama.cpp's q8_0 cache is (see Step 3). A per-head f32 scale or Q8_1-style sums might recover it; not attempted.
- `bfi-prefix` snapshot import/export of a quantized CPU state is WORKLOAD's file and was not changed here.
- f16 KV needs a hardware widening path (F16C `vcvtph2ps`) to be worth using on x86.
