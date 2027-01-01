# Qwen3.8-27B Q8_0 baseline on a Ryzen 7 7735HS (2027-01-01)

A local single-machine baseline of `unsloth/Qwen3.8-27B-GGUF:Q8_0` on the current
`bfi` release build: fit, fixed-token throughput, the agent-loop workload, and a
small deterministic coding-quality smoke. These observations describe one machine
under light desktop load. A local measurement does not qualify for a published
performance multiplier, and the smoke is not a general model ranking.

## Machine, versions, power

- CPU: AMD Ryzen 7 7735HS with Radeon Graphics (8 physical cores, 16 logical
  processors), 64 GiB (62.8 GiB) RAM, Windows 11 Pro.
- Power: AC (PowerLineStatus Online), active power scheme "High performance".
- Threads: `BFI_THREADS=8` for every load, bench and request below.
- Backend: CPU (no `BFI_BACKEND` set).
- Engine: `bfi 2026.12.35`, built from this checkout with
  `cargo build --release --locked -p bfi`. At build time HEAD was
  `793a93fb460d53f9c2e54c39561a32d69f90e45d` with uncommitted edits in
  `crates/bfi-engine/src/adapter.rs`, `crates/bfi-engine/src/fit_tests.rs` and
  `crates/bfi-engine/src/loader.rs` (82 insertions, 15 deletions). Those edits
  were committed later the same day as `43a3d6047a41cee4cfd2b616fd64cfd8dc6dd4c4`
  ("Fix adapter streams and consolidate fit reporting", parent `793a93f`,
  same three files with the same line counts), so the measured binary's engine
  code is that commit's; the commit also touched `bfi-node`, which the CLI
  build does not compile. The binary itself: `target/release/bfi.exe` SHA-256
  `fa98524285fa731a031498be490622282de56cf49257700421ca33f802507a07`.
- Model store: `BFI_MODELS_DIR=target/baseline-models` (isolated; the per-user
  store was not touched). `BFI_HF_TIMEOUT_MS` was left unset, so the pull used
  the code default: a 60-second silence timeout
  (`crates/bfi-store/src/hf/request.rs:11`, `const SILENCE =
  Duration::from_secs(60)`) with no limit on a download that keeps making
  progress. Note: the task brief called the default one hour; the code default
  is 60 seconds of silence, and that is what ran.

## Model

- Repo: `unsloth/Qwen3.8-27B-GGUF`, file `Qwen3.8-27B-Q8_0.gguf`
  (29,047,086,048 bytes), Hub revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`.
- `bfi pull unsloth/Qwen3.8-27B-GGUF:Q8_0` (resumable, sha256-verified by the
  pull itself against the Hub digest).
- Actual SHA-256 of the stored file (sha256sum after the pull):
  `a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348`.
  Its first 16 hex digits match the verified-download marker in the store
  (`Qwen3.8-27B-Q8_0.a680f44a06920e5d.gguf.partial` during the pull).
- GGUF metadata (header read directly): architecture `qwen35` (65 blocks,
  embedding 5120), context length 262,144, file type 7 (Q8_0), GGUF v3.
- Chat template (`tokenizer.chat_template`, 9,993 bytes): with no
  `enable_thinking` passed it renders thinking ON
  (`enable_thinking is undefined or enable_thinking is true`) and
  `reasoning_effort` defaults to `xhigh`. bfi passes neither variable, so
  every chat below ran with thinking on at the template's xhigh default.

## Fit

`bfi fit unsloth/Qwen3.8-27B-GGUF:Q8_0 --json` (default `--ctx 4096`), header
only:

```json
{
  "fits": true,
  "needBytes": 30676799488,
  "budgetBytes": 50556733440,
  "device": "cpu",
  "maxCtxThatFits": 155767,
  "breakdown": {
    "weights": 29036089344,
    "kv": 536870912,
    "state": 156893184,
    "activations": 842088448,
    "overhead": 104857600
  }
}
```

## Fixed-token throughput (`bfi bench`)

`bfi bench unsloth/Qwen3.8-27B-GGUF:Q8_0 --metrics-json` (defaults `--pp 512
--tg 128`), one run:

| Metric | Value |
|---|---|
| pp512 (513 actual prompt tokens) | 2.363 tok/s |
| tg128 | 0.243 tok/s |
| Time to first token (tg run) | 3.48 s |
| Model load | 198.8 s |
| Resident bytes (weights + prefix cache) | 29,364,969,992 (27.35 GiB) |
| Peak process memory | 39,605,202,944 (36.89 GiB) |
| Prefill kernel groups | `none` (no AMX / AVX-512-VNNI / i8mm on this CPU) |
| Device | cpu, 8 threads |

The decode rate is far below the machine's memory bandwidth (29 GB of weights
in 4.1 s per token ≈ 7 GB/s streamed). The bench measured, it did not explain;
no cause is claimed here. Consequences for the workloads below: a 2,048-token
cold prefill costs about 15 minutes and each generated token about 4 s, which
sets the recorded turn counts and token budgets.

## Agent-loop workload (`bfi bench-agent`)

Two departures from the defaults, both forced by this model's cost and
recorded here: the modes ran as separate `--only` processes (the interleaved
default loads the reuse and cold engines side by side, and two 27.35 GiB
residents would exceed what this 62.8 GiB machine can hold without swapping),
and the workload was cut to `--prefix-tokens 512 --turns 3 --gen 8` (defaults
2048/6/16) after a first `--prefix-tokens 2048 --turns 4` attempt measured
938 s for the turn-1 prefill alone and was stopped by a session timeout.

Measured (reuse mode, whole run, no other load):

| turn | mode | prompt tok | prefilled tok | TTFT ms | turn ms | generated |
|---|---|---|---|---|---|---|
| 1 | reuse | 613 | 613 | 277,053.8 | 304,430.9 | 8 |
| 2 | reuse | 614 | 614 | 305,266.5 | 333,431.0 | 8 |
| 3 | reuse | 614 | 614 | 336,618.7 | 368,687.7 | 8 |

| mode | turn-1 TTFT ms | median TTFT turns 2..3 ms | sum TTFT ms | sum turn ms |
|---|---|---|---|---|
| reuse | 277,053.8 | 320,942.6 | 918,939.0 | 1,006,549.6 |

Finding: **no prefix reuse on this model.** Turns 2 and 3 re-prefilled all 614
prompt tokens (the `prefilled tok` column equals the prompt length on every
turn), so reuse mode already measures the cold path. Turn 1 of the stopped
2,048-prefix run showed the same full prefill at 2,141 tokens. The mechanism
is not confirmed: `bfi fit` reports a 156,893,184-byte recurrent `state` for
this `qwen35` file beside its KV, and whether the prefix cache keeps or can
resume such an entry was not established here — on Qwen3 (KV-only) the same
benchmark forwards only the changed suffix (see
`workload-agent-loop-2026-12-23.md`). The separate `--only cold` run was not
repeated: with the cache disabled it would prefill the same 614 tokens per
turn that the reuse engine already did, and at the 2,048-token default each
cold turn costs about 16 minutes at the measured pp rate. TTFT rose per turn
(277 → 305 → 337 s) at a constant prefilled length, as the decode context
grew; no cause is claimed.

## Coding-quality smoke (deterministic)

Controls: `bfi serve` on loopback, OpenAI `/v1/chat/completions`,
`temperature: 0` (greedy in `crates/bfi-runtime/src/sample.rs`), `seed: 1`,
`stream: false`; the request was sent twice and required byte-identical.
Reasoning settings: bfi's template renderer passes only `messages`, `tools`,
`add_generation_prompt`, `bos_token` and `eos_token`
(`crates/bfi-runtime/src/chat/render.rs:39-45`); there is no `enable_thinking`
switch, so the model ran at its template default — thinking ON, reasoning
effort `xhigh` (the template's defaults when the variables are undefined).
Token budget: `max_tokens: 128`. The two planned tasks (configuration recall,
one code edit) were combined into a single 438-token request, and the budget
was set to 128 tokens, to keep the session within its time limit at 0.24–0.36
decoded tokens per second; the per-task design and the reduction are both
recorded here.

Measured:

| Run | Wall s | finish_reason | Prompt tok | Completion tok | cacheHit | TTFT ms | Decode tok/s |
|---|---|---|---|---|---|---|---|
| 1 (cold) | 755.0 (incl. 158.8 s load) | length | 438 | 128 | false | 235,989.4 | 0.356 |
| 2 (repeat) | 376.3 | length | 438 | 128 | true (438/438 cached, 0 forwarded) | 173.0 | 0.340 |

Results:

- **Determinism control: passed.** Both completions were byte-identical
  (greedy, fixed seed, same engine and model file).
- **Prefix cache at the server: hit.** The identical second prompt was served
  from the cache (TTFT 236.0 s → 0.17 s). Contrast with `bfi bench-agent`
  above, where a prompt sharing only a long prefix re-prefilled in full.
- **Both tasks ran out of budget in the reasoning block**
  (`finish_reason: length` on both runs). The 128 generated tokens are all
  `<think>` content. In that reasoning the model stated the three recall
  values correctly (1024 / 512 / 128) and located the edit bug
  (`lo = mid` when `xs[mid] < target` should advance past `mid`), but it
  never emitted the final answer or the corrected function. The recall task
  is therefore recorded as **answered in reasoning, truncated before the
  answer**; the edit task as **not answered**. Neither counts as a completed
  task.

## Tasks per hour

**Unmeasured.** No deterministic task completed end-to-end within the recorded
budget: at 0.24–0.36 tok/s with thinking forced on at `xhigh` and no switch to
shorten it, a 128-token budget is exhausted by reasoning before any answer.
A meaningful tasks/hour needs a budget that reaches an answer (at these rates,
tens of minutes per request) or a way to disable thinking, which this bfi
build does not expose. The raw cost inputs are measured above: about 4.1 s per
generated token at short context (2.8–2.9 s in the smoke's ~500-token window),
about 2.4 tok/s prefill, 199 s model load.
