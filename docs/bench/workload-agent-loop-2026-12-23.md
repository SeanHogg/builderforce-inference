# Workload benchmarks: agent-loop prefix reuse and draft-model speculative decoding (AI-15, 2026-12-23)

The question: even though bfi's raw CPU kernels are slower than llama.cpp b13628 and ik_llama.cpp (`cpu-prefill-2026-12-22.md`), does bfi win at the **workload** level for agent use? Two workloads were checked:

- (a) **time to first token (TTFT)** when an agent resends a long shared prefix every turn, with bfi-prefix reuse;
- (b) **decode tok/s with draft-model speculative decoding**.

**Short answer: no.** The data does not support a workload-level advantage over either engine on this machine. Both reference engines have the same two features, and each of them is faster in absolute terms. Details, numbers and the claims that *are* supported are below.

## What was built (commits 92bcfa7, 6731586)

- **Draft-model speculative decoding** in `bfi-runtime` (`crates/bfi-runtime/src/engine/draft.rs`, `spec.rs`):
  - A smaller GGUF with the target's vocabulary proposes `k` greedy tokens, and the target scores them in one batched `forward_each` pass. This is the same verify path prompt-lookup decoding already used.
  - Greedy acceptance reproduces plain greedy output exactly. Sampling uses the standard rejection rule for a point-mass draft.
  - A draft is refused at load if its vocabulary differs (logit count or token pieces), or if it has recurrent state. Example: `Bonsai-1.7B` (151669 logits) with a `Qwen3-0.6B` (151936) draft is refused, as observed.
  - Rejected tokens are rolled back on the target with `SeqState::rewind`, or with the existing snapshot path for recurrent targets. The draft rolls itself back on its next proposal (it rewinds to the shared prefix).
  - Off by default. `EngineOptions::spec_draft` / `--draft-model <gguf> --draft-len k` work on `run`, `serve` and `bench`. `Engine::set_draft_len(0)` switches the draft off on a loaded engine.
  - `bfi-node` already exposes draft-model speculation through `bfi-engine` (`draftModel` load option, `speculative: { draftLen }` per request), so its API was not changed.
- **Agent-loop benchmark**, `bfi bench-agent <gguf> --prefix-tokens N --turns T --gen G [--dump-prompts f.json]`. It loads two engines side by side, one with the prefix cache and one with the cache disabled, and interleaves them turn by turn. Every turn sends `<system: shared prefix> + <new user question>`. TTFT is measured with `Engine::generate_with_first`: it fires when the first token is chosen, before that token is forwarded, which is what a streaming client sees.
- **Prefix-reuse wiring.** Every `Engine::generate` (the CLI and the `bfi-server` path) already went through `bfi-prefix`. One wasted cost was removed: a KV-only prompt state is no longer copied into the cache at prefill, because the completion entry serves it by rewinding. That copy was about 0.5 GB for a 2k-token 0.6B prompt and sat inside TTFT. Batch prefill and recurrent states still copy. `bfi-prefix` now also skips building an entry that cannot fit its budget; a disabled cache used to copy it and then discard it.
- **Correctness tests:**
  - Toy-model unit tests (`engine/draft_tests.rs`): draft greedy == plain greedy for 5 noise/k settings, on KV and recurrent targets; resync by rewinding; vocab and recurrent refusal.
  - Rewind unit tests in `bfi-models`.
  - `tests/workload_live.rs`, run on real GGUFs:
    - target Qwen3-0.6B Q4_K_M with a Qwen3-0.6B Q8_0 draft: speculative greedy == plain greedy on all 5 prompts × 48 tokens (acceptance 75–100 %);
    - prefix reuse: the turn-2 prompt (832 tokens, 10 forwarded) gives **bit-identical** logits (max |diff| = 0) and identical tokens compared with the same prompt run cold.

## Review fixes after the first measurement (4cec4f8, f96e2de, c20f4e2)

- One draft resync rule (`resync_keep`) and one vocabulary check (`check_draft_vocab`) in `bfi-runtime`, used by both the native engine and `bfi-engine`'s speculator. `Session::rewind` goes through `SeqState::rewind`.
- The draft's KV cache is sized to min(draft, target) context. `bfi fit --draft-model` counts the draft's weights, KV and state. `--draft-len 0` loads the draft but leaves it unused.
- `generate_batch` no longer uses the draft, which keeps one sequence and would thrash between the batch's sequences.
- A failed generation still caches its prompt state.
- `Engine::generate_stream` / `generate_text_stream` report tokens and text as they are chosen. Requests with no output constraint are sampled from the model's logits without a per-token copy.
- `bfi-prefix` keeps only the used rows of an f16 / q8_0 KV cache (it used to keep all `n_ctx` rows). One `entry_bytes` formula counts every entry.
- `bfi-server` streams for real (see Follow-ups).

## Machine, versions, load

- AMD Ryzen 7 7735HS (8 cores / 16 threads, AVX2), 64 GB, Windows 11. 8 threads for every engine (`BFI_THREADS=8`, `-t 8`).
- bfi: commit 6731586, built `--release` from a clean clone of that commit. The shared checkout had other agents' uncommitted kernel work in it; that work is not in this binary.
- llama.cpp b13628 prebuilt `llama-server.exe`. ik_llama.cpp 4b410dc `llama-server.exe` / `llama-speculative.exe`, built with MSVC as in `vs-llama-cpp-2026-12-22.md`, with the server enabled (`-DLLAMA_BUILD_SERVER=ON`).
- Models (SHA-256):
  - Qwen3-0.6B-Q4_K_M.gguf `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`
  - Qwen3-0.6B-Q8_0.gguf `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c`
- **The machine was heavily loaded.** Other agents were compiling Rust and running tests. Total CPU sampled before each engine in each round ranged from 13 % to 100 % (logged per round below). Single runs vary by up to 5×. Engines were rotated per round (round r starts with a different engine), and medians are reported.

## (a) Agent-loop TTFT with a shared prefix

Workload:
- Qwen3-0.6B Q4_K_M, shared prefix of instructions, 24 tool JSON schemas and repo code.
- Prompt: **2110 tokens on turn 1, 2111 on turns 2–5**; each new turn differs in its last **28** tokens.
- 16 greedy tokens per turn, 5 turns, 3 rounds.
- The prompts are identical across engines (dumped by `bfi bench-agent --dump-prompts`). Both tokenizers produce the same counts: llama-server reported `prompt_n` 2110/2111, and 28 after the cache hit.

Commands:

```
bfi bench-agent Qwen3-0.6B-Q4_K_M.gguf --prefix-tokens 2048 --turns 5 --gen 16 --dump-prompts prompts.json
llama-server -m Qwen3-0.6B-Q4_K_M.gguf -c 8192 -t 8 -np 1     # fresh server per (engine, mode, round)
node llama-agent.mjs http://127.0.0.1:8091 prompts.json reuse|cold   # POST /completion, stream, temperature 0, cache_prompt true|false
```

TTFT for llama-server is measured client side, to the first streamed token (its own `prompt_ms` agrees within 10–80 ms). bfi is measured in process, so it does not pay HTTP. That favours bfi by a few ms, which is negligible at these magnitudes.

Round loads (% CPU before each engine): r1 bfi 17.8 / llama.cpp 58.5 / ik 30.4; r2 llama.cpp 55.5 / ik 50.1 / bfi 67.4; r3 ik 17.2 / bfi 18.5 (it rose during the run: two bfi turns took 54–68 s instead of about 6 s) / llama.cpp 100.

Medians over 3 rounds. "Turns 2–5" is the median within a round, then the median of the three rounds; per-round values are in brackets.

| engine | mode | turn-1 TTFT (cache miss) | TTFT turns 2–5 | Σ TTFT, 5 turns | Σ turn time, 5 turns |
|---|---|---|---|---|---|
| bfi | reuse | 64.0 s [47.6, 64.0, 80.1] | **2.11 s** [2.11, 1.65, 6.83] | 70.6 s | 93.7 s |
| bfi | cold | 50.7 s | 72.6 s [72.6, 50.5, 95.7] | 337.7 s | 377.1 s |
| llama.cpp b13628 | reuse (`cache_prompt`) | 17.1 s | **0.87 s** [0.61, 0.87, 1.01] | 20.6 s | 35.9 s |
| llama.cpp b13628 | cold | 18.1 s | 18.6 s [15.0, 18.6, 27.8] | 95.9 s | 112.8 s |
| ik_llama.cpp 4b410dc | reuse (`cache_prompt`) | 18.2 s | **0.40 s** [0.40, 0.45, 0.40] | 22.8 s | 29.8 s |
| ik_llama.cpp 4b410dc | cold | 19.5 s | 18.9 s [18.9, 22.3, 16.0] | 95.0 s | 103.0 s |

How to read the table:

- **Reuse works in bfi.** After turn 1, bfi prefills 28 of 2111 tokens, and steady-state TTFT drops **~25–34×**: the medians give 72.6 → 2.11 s = 34×, rounds 1 and 2 on their own give 34× and 31×, and the lowest cold median against the median reuse (50.5 / 2.11 s) gives 24×. The overloaded round 3 gave 14× (95.7 / 6.83 s). The logits are bit-identical to a cold run (test above).
- **llama.cpp's prompt cache gives the same kind of benefit:** 21× for llama.cpp and 47× for ik. Their absolute TTFT is lower: in steady state, bfi takes **2.4× as long as llama.cpp and 5.2× as long as ik**. Cold, bfi takes about 3.9× as long as either. bfi's larger reuse ratio comes only from its slower cold path.
- Why bfi's 28-token resume costs about 2 s:
  - the 28-token forward attends over 2.1k cached tokens, and bfi's long-context attention/decode is slow (16 tokens of decode at 2.1k context took about 4–6 s, against about 1.3 s for llama.cpp);
  - restoring the cached state copies the used K/V rows into a full-capacity buffer (measured 70 ms for a 734-token entry, about 0.2 s here).

  The first is forward-pass work owned by the decode workstream. The second is a known bfi-prefix cost (llama-server keeps the KV in its slot and copies nothing).
- A single-slot llama-server keeps only the last prompt in its slot, but b13628 and ik also keep a host-RAM prompt cache (`--cache-ram`, 8 GiB by default). bfi's multi-entry LRU is therefore not a structural advantage either.

## (b) Speculative decoding

### (b1) Larger target: Qwen3-4B Q4_K_M with a Qwen3-0.6B Q4_K_M draft

The downloads finished later in the session (Hugging Face ran at about 1.2 MB/s per connection once DNS resolved the CDN again):

- Qwen3-4B-Q4_K_M.gguf (Qwen/Qwen3-4B-GGUF) `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`
- Qwen3-1.7B-Q4_K_M.gguf (unsloth/Qwen3-1.7B-GGUF) `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897` (downloaded, not benchmarked)

Both SHA-256s equal the files' Hugging Face LFS ids.

`bfi bench Qwen3-4B-Q4_K_M.gguf --pp 1 --tg 128 --draft-model Qwen3-0.6B-Q4_K_M.gguf --draft-len 4`, 3 rounds, at bfi commit c20f4e2 built from the shared checkout (it held other agents' uncommitted kernel work). Plain and speculative decode are interleaved per prompt in one process, so both see the same load:

| round | load % | plain tok/s | with draft tok/s | ratio | acceptance | greedy output |
|---|---|---|---|---|---|---|
| 1 | 61.8 | 2.62 | 1.70 | 0.65× | 58.6 % (270/461, 119 passes)¹ | identical |
| 2 | 100 | 3.27 | 1.29 | 0.40× | 58.6 % | identical |
| 3 | 99.6 | 3.57 | 1.78 | 0.50× | 58.6 % | identical |
| median | | 3.27 | 1.70 | **0.50×** | | |

**At c20f4e2, a 0.6B draft made a 4B target about 2× slower on bfi.** The rerun below, with the phases timed, supersedes this paragraph's inference. Exactness holds: the output is identical in every round, and acceptance is the same in every round because greedy decoding is deterministic. Each verify pass keeps 270 / 119 = 2.3 drafted tokens plus the target's own token, so 3.3 tokens per pass. Four 0.6B draft steps cost roughly 0.8 of a 4B step (an unmeasured estimate, scaled from the two models' parameter counts; the draft's own step time was not timed in these rounds). On that estimate, to come out at 0.5×, one 5-token `forward_each` of the 4B target must cost about 5.7 single-token steps. So **bfi's small-batch forward is no cheaper per token than decode**: it does not amortise the weight reads over the 5 rows. Until it does, speculative decoding cannot pay off in bfi at any acceptance rate. This is kernel / forward-pass scope (qmatmul at t = 2–8), not speculation scope.

**llama.cpp and ik were not measured on this pair.** The machine was saturated (99–100 % CPU) by work outside this benchmark: a long-running GLM-4.7-Flash llama-server and another agent's benchmark server. llama.cpp's plain decode slowed sharply on the second prompt (about 0.35 tok/s, read off the server log during the run; that log was not kept, so the figure is not backed by committed evidence), and the client's 300 s request timeout cut the round short. Only one prompt's result survives (`llamacpp-plain-partial.jsonl`: 2.52 tok/s). No cross-engine claim is made for the 4B pair.

### (b1, rerun) Where a verify pass spends its time

`SpecStats` now times each verify pass in four parts:
- the proposal (the draft model's steps);
- the target's `forward_each`;
- judging the drafted rows (masking, argmax / acceptance, the accept loop);
- the rollback.

`bfi bench` prints the split. Same command, 3 rounds, run by `scripts/spec-phases.ps1`. Each round is the bench's own A/B: plain and speculative decode are interleaved per prompt in one process. Since 15b000a the phase line separates the two units:
- per **verify pass**: forward_each + judge + rollback;
- per **proposal**: the draft's steps.

The counts are printed side by side. A proposal that drafts nothing (the draft runs out of budget) is still a proposal, so there is one more proposal than verify passes (120 against 119).

Provenance (`results/spec-phases-Qwen3-4B-Q4_K_M-Qwen3-0.6B-Q4_K_M-15b000a/provenance.txt`, written by the script itself):
- the script builds `bfi` from `git archive` of HEAD, so uncommitted work in the checkout cannot reach the binary;
- HEAD was 15b000a (the script's own commit), and the bfi.exe SHA-256 was `bd1602b4…c988d0088`;
- the checkout's `git status --porcelain`, and the SHA-256 of the raw `git diff HEAD` bytes (`0bcbd3cf…fb378f29b`), are recorded too. That is what the build left out: peers' uncommitted bfi-core / bfi-models / `fit` work.

The figures:
- "Load" is the median whole-machine CPU over the round, sampled every 5 s, and it includes the benchmark itself.
- With the benchmark stopped (60 s before and 60 s after the rounds, in `load.txt`), the machine read 21.2–28.7 % (median 25.2) before the rounds and 8.5–28.0 % (median 11.3) after them.
- The ratio column is each round's own ratio. Its median row is **the median of those per-round ratios**, not the ratio of the median tok/s columns.
- The phase figures **include the priming passes**, as the acceptance counts do: each prompt is primed once before it is timed.

| round | load % (median) | plain tok/s | with draft tok/s | ratio | per verify pass: forward_each (plain steps) | judge | rollback | per proposal: propose |
|---|---|---|---|---|---|---|---|---|
| 1 | 90.4 | 4.15 | 5.84 | 1.41× | 377.1 ms (1.56) | 0.62 ms | 0.00 ms | 174.2 ms |
| 2 | 91.0 | 4.49 | 5.98 | 1.33× | 369.3 ms (1.66) | 0.67 ms | 0.00 ms | 168.9 ms |
| 3 | 88.7 | 4.17 | 6.34 | 1.52× | 350.7 ms (1.46) | 0.69 ms | 0.00 ms | 159.1 ms |
| median | | 4.17 | 5.98 | **1.41×** (of per-round ratios) | **1.56** | | | |

Acceptance was 58.6 % (270/461 over 119 verify passes and 120 proposals), and the greedy output was identical in every round.

Earlier runs of these 3 rounds:
- at 980f289, clean export, 74–100 % load: 1.41× / 1.36× / 1.43× (median 1.41×), with the propose time divided by verify passes rather than by proposals. Evidence is in `results/…-980f289/`, copied there from that script's output folder.
- at c2c91f8, built from the shared checkout: 1.21× / 1.31× / 1.32× (median 1.31×). Evidence is in `results/spec-phases-Qwen3-4B-Q4_K_M-Qwen3-0.6B-Q4_K_M/`, without provenance.

The reading below holds for all three runs.

Reading:
- **Outside `forward_each`, nothing is worth fixing.** Judging and rollback together take at most 0.69 ms of a 351–378 ms verify pass, under 0.2 %. The rest is model forwards.
- **The draft's four steps are measured.** Per proposal, they cost 0.72, 0.76 and 0.66 of a plain 4B step (propose ÷ (1/plain tok/s)). That backs the earlier unmeasured estimate of 0.8.
- **The 5-token `forward_each` costs 1.5–1.7 plain steps**, not the ~5.7 inferred above.
- With the verify-batching kernels, **a 0.6B draft speeds up the 4B target 1.41× (median of 3 per-round ratios, 1.33–1.52×)**. The earlier 0.50× came from an un-batched verify pass, at c20f4e2.
- The remaining lever is the propose share, about 30 % of a verify cycle (propose + verify pass). It is the draft model's own decode speed. A smaller k when acceptance is low, or a faster draft forward, would cut it.

### (b2) Same-size pair (mechanics check)
What was measured: Qwen3-0.6B Q8_0 as the target and Qwen3-0.6B Q4_K_M as the draft, both on disk. That is a **same-size pair**: the draft costs about as much as the target, so no engine is expected to gain. This run checks the mechanics (acceptance, overhead, exactness) across engines, not the speed-up.

Setup: three chat prompts (the same text for every engine, from `bench.rs` / `llama-spec.mjs`), each primed first, then 128 greedy tokens; k = 4; 5 rounds. Decode tok/s:
- bfi: (tokens − 1) / time after the first token, plain and speculative interleaved per prompt in one process;
- llama-server: `predicted_per_second` from `timings`.

Commands:

```
bfi bench Qwen3-0.6B-Q8_0.gguf --pp 1 --tg 128 --draft-model Qwen3-0.6B-Q4_K_M.gguf --draft-len 4
llama-server(b13628) -m <target> -c 4096 -t 8 -np 1 -md <draft> --spec-type draft-simple --spec-draft-n-max 4 --spec-draft-n-min 0 --spec-draft-p-min 0
llama-server(ik)     -m <target> -c 4096 -t 8 -np 1 -md <draft> --spec-type draft:n_max=4,n_min=0,p_min=0
```

Round loads: 100 / 82 / 26.6, 54.6 / 34.7 / 97.4, 18.5 / 71.4 / 41.3, 94.9 / 99.5 / 64.4, 84.6 / 66.3 / 72.4 (%). In rounds 1–2 the llama.cpp draft server ran **without** speculation: b13628 needs `--spec-type draft-simple`, and `-md` alone loads the draft but does not use it; it reported 0 drafted tokens. Those two rounds were dropped, so llama.cpp-draft has n = 3.

| engine | plain tok/s (median, per round) | with draft (median, per round) | acceptance |
|---|---|---|---|
| bfi | 6.81 [6.03, 7.58, 10.87, 2.58, 6.81] | 6.48 [6.48, 9.78, 8.62, 1.90, 5.44] | 87.5 % (300/343)¹ |
| llama.cpp b13628 | 7.76 [7.76, 15.91, 16.74, 0.93, 2.81] | 9.20 [12.08, 9.20, 4.04] | 88.9 % |
| ik_llama.cpp | 13.75 [13.75, 10.51, 15.63, 15.77, 7.48] | 5.79 [5.79, 3.00, 13.60, 5.99, 5.42] | 85.2 % |

¹ bfi's count includes the priming generation of each prompt (2 tokens, run with the draft on so the draft's sequence is warm), as the bench output says ("priming included"); llama-server's counts are for the timed requests only. Without priming the bfi rate differs by at most a few drafted tokens per prompt.

Why the two runs use opposite quantization pairs: the live exactness test (`workload_live.rs`) takes a Q4_K_M target with a Q8_0 draft, the cheapest target on disk, because it only checks that speculative greedy equals plain greedy, which must hold for any pair. This section uses a Q8_0 target with a Q4_K_M draft, so the draft is the cheaper of the two, as it must be for a speed comparison, even if only slightly.

Reading:
- **Exactness holds on real models.** bfi's speculative output was **identical** to its plain greedy output in all 5 rounds (the bench compares the texts), and in the live test above.
- **Acceptance is the same in all three engines** (85–89 %), as expected for the same draft and target.
- The bfi speed ratio per round (0.74–1.29×, median 0.80×) is at the noise level, and on a same-size pair it is not expected to be above 1. The load swings (llama.cpp plain ranged 0.93–16.7 tok/s) make every row of this table too noisy to rank engines. No claim is drawn from it.

## Claims

Supported by this data:
1. bfi's prefix reuse is wired into the engine path the CLI and `bfi-server` use. It resumes a 2.1k-token agent prompt by forwarding only the 28 new tokens, cuts bfi's own steady-state TTFT ~25–34× (72.6 s → 2.1 s, median of 3 rounds), and gives bit-identical logits.
2. bfi's draft-model speculative decoding is exact: speculative greedy equals plain greedy on real Qwen3 GGUFs, including a 4B Q4_K_M target with a 0.6B draft (3 rounds). It reaches 87.5 % acceptance on the same-size 0.6B pair, the same as llama.cpp and ik, and 58.6 % on the 4B target.
3. A draft with a different vocabulary is refused at load.

Not supported (the data contradicts them):
- "bfi has lower agent-loop TTFT than llama.cpp / ik". With their prompt caches on, llama.cpp is 2.4× and ik 5.2× faster in steady state; cold, both are about 3.9× faster. **llama.cpp's prompt cache gives the same TTFT benefit.**
- Any speculative-decoding speed-up claim against other engines: they could not be measured on the 4B pair under the load at the time. At c20f4e2, bfi's draft decoding ran at 0.50× plain decode. After the verify-batching kernels (31ab4bf), it runs at **1.41×** plain decode on the same pair (median of 3 per-round ratios, (b1, rerun), built at 15b000a from a clean export; also 1.41× at 980f289). That claim is about bfi against itself, at 89–91 % median machine load during the rounds (25 % idle before, 11 % after).

## Follow-ups

- ~~Make a small-batch forward cheaper per token than decode.~~ Done by the kernels workstream (31ab4bf): a 5-token verify is now 1.5–1.7 plain steps, and the draft pays 1.41× ((b1, rerun), at 15b000a). Still to do: run the llama.cpp/ik rows on an idle machine: `scripts/spec-round.ps1 -Round r -Target Qwen3-4B-Q4_K_M -Draft Qwen3-0.6B-Q4_K_M`, then `scripts/stats-spec.mjs`. `llama-spec.mjs` uses non-streamed requests, so a request over 300 s hits Node's fetch timeout; under heavy load, lower `-N` or stream.
- bfi's TTFT and decode at 2k+ context are dominated by the forward pass (attention over the cached keys), which is decode-workstream scope.
- `bfi-prefix` restore copies the used rows into a fresh full-capacity buffer on every hit (about 0.1 ms per token for 0.6B).
- ~~`bfi-server`'s `stream: true` responses are produced after `Engine::generate` returns.~~ Fixed (INF-G021, c20f4e2): every dialect now streams text as it is generated (`Engine::generate_text_stream`). Measured with `scripts/stream-ttft.mjs` against `bfi serve` on Qwen3-0.6B Q4_K_M, 48 tokens, warm: first text after 54–204 ms, against 1.4–2.8 s for the whole response (OpenAI chat 204 / 1504 ms, completions 66 / 2789, Anthropic messages 76 / 1502, Ollama chat 62 / 1420, Ollama generate 54 / 2565). Requests with tools enabled are still answered whole, because a tool call is only known once it has been parsed.

## Evidence

Everything needed to rerun or re-read the numbers is in [`workload-2026-12-23/`](workload-2026-12-23/):

- `scripts/`: `agent-round.ps1` and `spec-round.ps1` (one round of each benchmark; set `BFI_BENCH_DIR` to a folder with `models\`, `llamacpp\` and `ik\`), `llama-agent.mjs` and `llama-spec.mjs` (the llama-server clients), `stats-agent.mjs` and `stats-spec.mjs` (the medians in the tables), `dl-ranges.sh` (the resumable ranged downloader), and `stream-ttft.mjs` (the streaming check).
- `results/agent-Qwen3-0.6B-Q4_K_M/` and `results/spec-Qwen3-0.6B-Q8_0-Qwen3-0.6B-Q4_K_M/`: the per-round bfi tables (`bfi-r*.md`), the llama-server request results (`*.jsonl`), the round loads (`load.txt`), and the exact agent prompts (`prompts.json`). Server logs and model files are not included.
- `results/spec-phases-Qwen3-4B-Q4_K_M-Qwen3-0.6B-Q4_K_M-<sha>/`: the three `bfi bench` outputs of (b1, rerun) per build (15b000a is current; 980f289 and the sha-less c2c91f8 run are earlier), with `provenance.txt`, with the per-pass phase lines (`bfi-r*.txt`), and the load samples with the round boundaries (`load.txt`). Produced by `scripts/spec-phases.ps1`.
