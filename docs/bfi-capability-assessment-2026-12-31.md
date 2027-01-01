# BFI capability assessment — 2026-12-31

## Executive assessment

**Status: advanced beta with strong CPU inference and a substantial Synapse Model Studio, but incomplete public model management, created-model evaluation, true concurrent execution, and GPU/browser readiness.**

**Primary product goal:** run the best open coding model that is practical on the reference PC. The current target is **Qwen4-35B-A3B**, followed by **GLM-5.3-Flash**. Model selection is based on expected coding quality per hour on that hardware; missing BFI support is engineering work, not a reason to reject the target.

**Primary product metric:** verified coding tasks completed per wall-clock hour, including failures and retries. Tokens/s, time to first token (TTFT), memory, and engine parity explain that result; they do not replace it.

**Current evidence gap:** that primary metric is still unmeasured for every candidate on this PC, including the Qwen3.8-27B Q8_0 baseline. Among the listed coding candidates, only Qwen3.8-27B Q8_0 currently passes `bfi fit`. Fit is not generation, tool-calling, or Synapse parity.

The strongest existing differentiator is the native Rust CPU engine: broad GGUF support, strong measured small-model throughput, prefix reuse, LoRA loading on five dense families, embeddings, and disk-paged mixture-of-experts (MoE) models. The unifying opportunity is a measurable lifecycle: **create → evaluate → publish → download → serve → monitor**.

This reconciliation combines the original assessment, reviewer corrections, implementation coordination, coding-model updates, and a same-day recheck of the cited trees, model cards, Actions runs, and header-only `bfi fit` results. It removes the earlier GLM-4.7-Flash-first and Devstral-first recommendations as product direction; those models remain comparison candidates.

## Scope and verification

- Engine findings were checked at `743072c`. Current `origin/main` is `3d8cd0b`, which changes only `app/scripts/{branding,build,welcome}*`; it does not change the inference findings.
- P0 items 1–6 are on `main` as of 2027-01-01 and were reviewed the same day; the P0 section records what that review corrected. No release carries them yet. Item 7 is partly open.
- Relevant Synapse integration was reviewed in `Builderforce.ai` at `b574f6dd5`, especially `clients/vscode`, `packages/model-studio`, `packages/local-inference`, and `packages/model-artifact`. Those cited files were unchanged at current HEAD `6345097c5`.
- Release, CPU, software-GPU, family, embedding, and manifest workflows passed on `743072c`. The latest architecture-parity run passed on `dde1ebb`.
- [BuilderForce Desktop installer verification](https://github.com/SeanHogg/builderforce-inference/actions/runs/53074685240) passed on `3d8cd0b`. Installer verification and publication are separate events.
- The [Synapse extension release run](https://github.com/SeanHogg/Builderforce.ai/actions/runs/53074490669) failed. The successful installer run therefore does not establish that the corresponding new VSIX is published.
- Recorded benchmarks and fresh header-only `bfi fit` checks were reviewed, then rerun on the reference PC with `bfi 2026.12.35`. Full-model inference and coding benchmarks were not rerun during this reconciliation.

## Current implementation status

| Area | Reconciled status |
|---|---|
| Core inference | Nine CPU architecture families: `mamba`, `qwen3`, `qwen35`, `llama`, `gemma3`, `phi3`, `qwen3moe`, `glm4moe`, and `deepseek2` (`README.md:17-18`). `glm4moe` and `deepseek2` have first-block parity, not full-model parity. Speculative decoding, prefix caching, embeddings, and OpenAI/Anthropic/Ollama generation APIs are present. LoRA merge is limited to `qwen3`, `qwen35`, `llama`, `gemma3`, and `phi3` (`README.md:226-230`). CLI/server and Node/`bfi-engine` support are different matrices: `bfi-engine` still refuses `deepseek2` (`crates/bfi-engine/src/expert_sizes_tests.rs:109-117`). |
| Synapse Model Studio | Dataset, training, optimization, evaluation, export, model, and timeline surfaces (`packages/model-studio/src/ModelStudio.tsx:20-80`). Training includes LoRA, continued pretraining, full training, Mamba, memory, and hybrid modes (`packages/model-studio/src/components/training/AITrainingPanel.tsx:1-3`). |
| Created-model serving | Registered GGUF and LoRA artifacts download with manifest/digest verification into `tenant/<artifactId>` and are served by the extension's native worker (`clients/vscode/src/models/tenantModelRows.ts:118-129`, `clients/vscode/src/hostBfi/runtime.ts:161-196`). Other formats require conversion or cloud serving. |
| Public model management | On `main`, not in a release: `/api/pull` and `/api/delete` really download and delete, behind `--allow-model-writes` with an API key on loopback, and answer 403 otherwise (`crates/bfi-server/src/handlers/manage.rs`). At `743072c` they returned scripted success. Synapse's own downloader uses `hostModelProvisioner` / `store.download` and does not call these routes. |
| Output constraints | On `main`, not in a release: unsupported GBNF and unenforced `json_schema` are rejected with a 400 before streaming or model loading, and the enforced subset (token-id unions, single literals, JSON-object prefix) is advertised by `bfi_runtime::grammar_supported`. At `743072c` unsupported GBNF fell back to unconstrained decoding and `json_schema` set `json_object`, constraining only to a JSON-object prefix without enforcing the schema. Full JSON Schema/GBNF enforcement remains. |
| Concurrency | The server holds one engine mutex for a whole generation (`crates/bfi-server/src/lib.rs:64-68`). `generate_batch` interleaves scheduler steps but still runs model forwards per sequence (`crates/bfi-runtime/src/engine/batch.rs:11-16`). |
| Runtime convergence | CLI/server and Node/browser have separate engine paths. The Node migration to the shared runtime remains separate from batching (`docs/design/gpu-by-default.md:37-48`). |
| GPU | Qwen3 is available through opt-in resident WebGPU on selected formats. On the reference PC the GPU is the integrated Radeon, where README records GPU decode slower than CPU. The RTX 4050 comparison is a different laptop and remains behind llama.cpp. Physical-device coverage is narrow. |
| Release | `bfi` 2026.12.35 is published. CLI binaries remain unsigned (`docs/cli-release.md:1-3`), and BuilderForce Desktop has no self-update service (`app/README.md:90-94`). |

**M4 is partial.** `docs/PRD-native-engine.md:7` labels M2–M6 shipped, but M4 requires complete management contracts, three-dialect tool calls, four concurrent streams, import support, and fit accuracy within 5% on three models (`docs/PRD-native-engine.md:224-234`). Those criteria must remain open until demonstrated. Fit accuracy within 5% of measured peak RSS/VRAM is still unreported here. `import-ollama` exists as a CLI command and was not re-proved in this reconciliation.

## Metrics and evidence

| Area | Measured result | Interpretation |
|---|---|---|
| Repository size | 15 crates, 1,077 tracked files, 761 Rust files, 128,573 Rust lines | Substantial native engine and integration surface |
| Tests | 2,477 Rust test attributes across unit and async tests | Extensive test base; not a coverage percentage |
| CPU prompt processing, 2026.12.33 | Highest median in all 10 comparisons; 9 had non-overlapping ranges against every alternative | Strong exact-512-token Qwen/Bonsai results (`docs/bench/three-engine-ci-2026-12-31.md:9-35`) |
| CPU relative speed | Approximately 1.03–1.71× against the best dense-model alternative; 1.89–4.55× for Bonsai | Particularly strong for the project's low-bit formats |
| CPU decode | 9 clear wins and 1 tie across 10 server-CPU cases from 2026-12-26; 5 wins and 1 tie across 6 desktop cases from 2026-12-28/29 | Good decode performance on the measured models and CPUs. These dates are older than the 2026.12.33 prompt run. |
| Prefix reuse | Qwen3 0.6B: 34× TTFT on a loaded Ryzen follow-up. Qwen3.5 0.8B checkpoint follow-up: 32.4× on Xeon (41,417 ms → 1,279 ms) and 29.5× on Neoverse (15,539 ms → 526 ms) | High value for stable agent prefixes; does not measure cold prefill (`README.md:95-97`, `docs/design/prompt-state.md:55-61`) |
| Node loading | 230.1 ms Bonsai 1.7B; 411.1 ms Qwen3-0.6B Q8_0; 388.3 ms Qwen3-Embedding 0.6B | Good warm-cache small-model load performance (`docs/bench/model-loading-2026-12-27.md`) |
| RTX 4050 GPU | First 31 December table: llama.cpp 24–30× at prompts and 2.7–5.4× at generation | Directional only: BFI generated 32 tokens after a prompt while llama.cpp generated 64 from empty context. A later change on the same page made BFI prompts 1.7–2.1× faster and did not remeasure llama.cpp. Rebaseline on matched workloads. Do not carry these ratios onto the reference PC. |
| Large MoE | 73 GB GLM 4.5 Air: about 0.9–1.2 tok/s and 25 s TTFT | Useful for background work, with substantial paging cost |
| Browser CPU | Bonsai 1.7B: 1.79 tok/s and 498 s TTFT | Not interactive for agents; browser WebGPU remains unmeasured (`crates/bfi-web/README.md:18-31`) |
| Embeddings | Qwen3-Embedding 0.6B browser/native minimum cosine 0.999366; Node/native 1.000000 | Browser-specific drift, not a Node or Bonsai regression. Keep `r3`/`r3-web` and `r4`/`r4-web` indexes separate. |
| Primary coding metric | No recorded verified tasks/hour for any candidate on the reference PC | Tokens/s and fit results cannot stand in for this metric |

Instrumentation has a useful foundation: one `GenerationClock` defines timing across CLI, server, and benchmarks, and Model Studio defines eight journey stages from dataset through routing (`crates/bfi-runtime/src/serve_metrics.rs:1-25`, `packages/model-artifact/src/telemetry.ts:11-68`).

Measurement gaps remain:

- `residentBytes` is weights plus prefix cache, not total process memory; separate draft weights and other working memory are excluded (`crates/bfi-runtime/src/serve_metrics.rs:203-220`).
- GPU busy-time measurement can materially reduce decode throughput, so profiling must be sampled or isolated (`docs/bench/rtx-4050-windows-2026-12-31.md:70-76`).
- The comparative engine benchmark is manually dispatched (`bench-engines.yml:20-22`). The PRD's proposed 5% regression block must use matched builds in the same job, not absolute results from variable hosted CPUs.
- Thinking defaults will dominate tasks/hour. Qwen4 defaults to thinking with `reasoning_effort=high` and `preserve_thinking`. GLM-5.3-Flash defaults to `reasoning_effort=max`. Any tasks/hour comparison has to pin those settings, the harness, and the output budget.

## Coding-model strategy

### Reference hardware and target order

Reference PC: Ryzen 7 7735HS (8 cores), 64 GB DDR5-4800, integrated Radeon graphics, 1 TB WD Green SN3000, 268.8 GB free on `C:` as measured on 2026-12-31.

1. **Qwen4-35B-A3B:** primary target because it combines competitive reported coding quality, low active parameters, and a file set that fits the PC. It does not currently load in BFI.
2. **GLM-5.3-Flash:** second target. Sparse-attention work can be shared with Qwen4. The official card names Manifold-Constrained Hyper-Connections, not Qwen4's four-branch gated residual, so residual work stays unshared until the GGUF ops are compared. The model requires much larger paged weights.
3. **MiniMax-M3.1-Flash and larger frontier models:** later references if paging and licensing permit. MiniMax `UD-Q4_K_XL` at 249 GB fits the free disk and does not fit in 64 GB RAM.
4. **Qwen3.8-27B Q8_0:** current baseline candidate and the only listed coding candidate that `bfi fit` accepts today. Its Q4 files are not currently accepted by BFI.
5. **GLM-4.7-Flash and Devstral Small 2:** comparison candidates, no longer the primary product direction.

Reported DeepSWE v1.1 scores come from different publishers and harnesses, including Codex, mini-swe-agent, and Claude Code, with different context limits. Small differences are ties until measured by the same Synapse evaluation.

| Model | Reported DeepSWE | Parameters | Smallest / Q4 files | Licence and reference-PC implication |
|---|---:|---|---|---|
| **Qwen4-35B-A3B** | 61.8 | 35B total, 3B activated + 20B n-gram + 2B MTP | 21.9 / 35.2 GB | Apache 2.0. Disk fits; primary target. The 21.9 GB file is `UD-IQ1_S`, an IQ type BFI does not read. |
| **GLM-5.3-Flash** | 63.4 | 320B total, 18B active | 93 / 200 GB | MIT. Requires disk paging; second target. The 93 GB file is an IQ1 build BFI does not read. |
| MiniMax-M3.1-Flash | 73.7 | 428B total, 23B active | 129 / 249 GB | MiniMax Community License: commercial use needs attribution, and yearly revenue above US$20 million needs prior written authorization. Later paging candidate. |
| Qwen3.8-Flash-Next | 58.7 | 125B total, 6B active + 51B n-gram | 66 / 111 GB | Qwen Community License 1.0. Commercial use in a Model-as-a-Service or AI Work Assistant product needs a separate Qwen licence. Test only after Qwen4. |
| DeepSeek-V4.1-Flash-1214 | Not compared | Hugging Face lists 763B params | 233 / 507 GB | MIT. Q4 does not fit the free drive space. |
| Kimi K3.1 Pro | 75.5 | 2.8T total, 104B active | Published weights about 1,561 GB | Custom licence; larger than the drive. |
| Qwen3.8-27B | 42.2 | 27B dense | Q8_0 needs 30.68 GB in BFI's fit plan | Apache 2.0. Baseline candidate; preferred Q4 formats need support. |

Qwen4's official card describes 35B parameters with 3B activated, plus the n-gram table and MTP. A separate rough bandwidth calculation using approximately 3.8B effective active Q4 parameters gives about 2.3 GB/token and a theoretical **33 tok/s** ceiling at 76.8 GB/s. That ceiling counts active weights only. It omits n-gram table traffic, KV, DeltaNet state, and expert routing. Unsloth documents Engram/n-gram offload to SSD. Real throughput will be lower, and **100 tok/s is not a plain-CPU target for Qwen4 on this PC**. The earlier generic 500 prompt / 100 decode targets must remain model- and device-specific, never shared acceptance criteria.

GLM-5.3-Flash and MiniMax require paging. BFI measured only 0.9–1.2 tok/s with the smaller GLM 4.5 Air, so these models should initially target background work rather than interactive chat.

### File-specific compatibility findings

Support must be tracked by exact artifact, quantization, backend, and operation. A successful header check or partial-layer benchmark is not full-model or Synapse support. Disk fit for an IQ file is not engine support.

These header-only `bfi fit` results were reproduced on the reference PC with `bfi 2026.12.35` on 2026-12-31.

| Candidate | Fresh or verified compatibility finding |
|---|---|
| Qwen4-35B-A3B | The main UD-Q4_K_M shard is rejected on GGML type 23 (`IQ4_XS`) on `blk.0.ffn_gate_exps.weight`. Q8_0 reaches the architecture check and is refused as `qwen4exp`, which BFI does not implement. A generic `unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M` fit request instead selected the shorter `MTP/dflash-...` path and refused `dflash`; this is a file-resolution issue, not evidence that the main model is DFlash. Pin the exact main shard and revision. |
| Qwen3.8-27B | UD-Q4_K_M is rejected on type 23 (`IQ4_XS`); Q4_0 is rejected on type 3 (`Q4_1`). **Q8_0 passes fit** with `needBytes=30,676,799,488`, weights `29,036,089,344`, and `maxCtxThatFits=155,767`. Fit does not establish full-generation or addon parity. |
| GLM-4.7-Flash | CLI fit passes at `needBytes=19,426,165,248`. The first three blocks have parity coverage (`bench/models.mjs:58-59`), but full-model parity is open. Synapse's native `bfi-engine` explicitly rejects `deepseek2` even when expert sizing succeeds (`crates/bfi-engine/src/expert_sizes_tests.rs:109-117`, `crates/bfi-engine/src/support_tests.rs:90-94`). |
| Devstral Small 2 | BFI rejects its GGUF architecture `mistral3`. Q4_K_M is 14.33 GB. It remains a useful external quality reference through llama.cpp. |
| GLM-5.3-Flash | Needs new sparse-attention support, a comparison of its mHC residual path against Qwen4's gated residual, exact artifact selection, and paged execution. Its official card confirms 320B total and 18B active parameters. |

Sources: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.8 GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash), [Devstral Small 2](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512), [Devstral GGUF](https://huggingface.co/bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro).

### Engine work required for Qwen4

| Part | Current state | Implementation direction |
|---|---|---|
| Gated DeltaNet | Built for `qwen35`; not combined with MoE | Prove `qwen35moe` first on Qwen3.6-35B-A3B, isolating this combination from Qwen4's new operations. |
| MoE placement | Resident and paged experts exist | Preserve `BFI_EXPERT_MEMORY`, path-backed loading, output equivalence, and memory-pressure behavior. |
| Sparse attention and indexer | Missing | Add as a family-selected module and compare each operation against llama.cpp. Also useful for GLM-5.3-Flash and DeepSeek V4.1. |
| Four-branch gated residual | Missing | Add independently with parity fixtures. GLM-5.3-Flash uses mHC; share residual work only after the GGUF ops match. |
| N-gram embedding | Missing | Define sequence-state and storage ownership. Measure resident versus disk-backed lookup, cold reads, warm hits, and 32 GB feasibility. |
| `IQ4_XS` and other published types | Missing | Add type support with golden dequantization and real-model checks. Do not substitute a quant silently. IQ support is also required before the smallest published Qwen4 and GLM-5.3-Flash files can load. |
| Tokenizer, template, and tools | Missing | Pin the reference tokenizer and template. Qwen4 warns that its compatibility Jinja template can produce different token IDs from the reference processor. Address OWN-G057, parallel calls, reasoning text, and `tojson` compatibility. |
| MTP / DFlash | Separate acceleration path | Establish plain generation first. Evaluate MTP separately and never include it in plain-engine speed comparisons. |
| Vision encoder | Not required for the first text coding target | Skip it cleanly while proving text-only operation; define multimodal support separately. |

## Unified recommendations and order of work

### P0 — Make public behavior truthful

Start with small, independently testable changes.

**Review of 2027-01-01.** The access gate, atomic publishing, digest checks and the refusals before a stream held up. The review corrected these:

- The one-hour limit covered the whole download, so it cut any transfer that took longer, in `bfi pull` too. It is now a 60-second limit on silence, with none on the whole download.
- A model pulled as `org/name:quant` could not be used by that name unless its file was called exactly `quant.gguf`. Chat, show and delete now accept the name or its alias, and so does `bfi run`.
- Deleting was refused once any model had been loaded, and no public route unloads one. An idle loaded model is now unloaded and deleted; a busy engine still answers 409.
- A load could start between the delete's check and the removal. The delete now holds the engine for the removal.
- A full disk was reported as a Hub failure. Errors now carry their kind: 404, 409, 502, 507 or 500. Once a streamed pull has begun, a failure is its `error` line instead.
- Free disk space is checked before a transfer, and a streamed pull reports bytes as they arrive.
- A pull name must be exactly `org/name`, and aliases come from the server's own store.
- An empty Ollama `format` means no format. `/v1/messages` refuses `output_config.format` and `output_format` instead of ignoring them.

Known limits:

- A file with no published sha256 is installed. The API answers `verified: false` and `bfi pull` says so.
- On a network drive, a memory file system (tmpfs) or a subvolume that is not mounted itself, the free space is unknown, so the pull goes ahead without that check.
- Tenant and store scoping does not go beyond the one API key.

1. **Implemented.** With writes disabled, `/api/pull` and `/api/delete` answer 403 in JSON, streamed or not, and the store is proven untouched (`crates/bfi-server/tests/pull_delete_refuse.rs`). The old false-success tests are replaced.
2. **Implemented.** Unsupported grammars and unenforced `json_schema` are rejected with a 400 before streaming or model loading. The supported subset is advertised through `bfi_runtime::grammar_supported`, and the refusal message is shared (`bfi_runtime::JSON_SCHEMA_UNSUPPORTED`). A JSON-object prefix mask is still not schema compliance; full enforcement remains a later capability change.
3. **Implemented.** Writes need `--allow-model-writes` (or `BFI_ALLOW_MODEL_WRITES`), an API key and a loopback bind, checked before the bind and again in the handlers. A tenant base with adapters over it is not deleted. A pull needs a Hub-reported size for every file, is capped at 256 GiB and must fit on the disk.
4. **Implemented.** CLI and server share `crates/bfi-store`. A wrong digest publishes nothing; bytes no published sha256 covered are never called verified.
5. **Implemented.** Pull and delete run off the async workers and one at a time. Pulls publish atomically, resume partial downloads and stop when their client leaves.
6. **Implemented.** The lifecycle test runs the real router against a local Hub through public routes only: pull, list, restart, load, chat, delete, restart, absence.
7. `docs/PRD-native-engine.md` now describes the current Synapse download path (the extension's verified downloader) and the server's real `POST /api/pull` behind `--allow-model-writes` with an API key on loopback (403 by default). Remaining: make the server route match `hostModelProvisioner` / `store.download` closely enough for the extension to use it.

**Exit:** no false-success responses; management authorization is tested; the lifecycle passes through public APIs. Full JSON Schema/GBNF enforcement is a later capability change, with completed-output validation and cross-dialect tool tests.

### P1 — Establish reproducible evidence and complete evaluation

**Second review of 2027-01-01.** P1 is not complete. Reviewed by reading: engine commit `8e12b08` (on `main`) and Builderforce.ai `130d614a3` (not pushed). This list replaces the first review's; what is not named here as open was fixed.

Must fix, engine:

- **`main` is red.** `an_adapter_is_the_base_weights_and_the_f32_merge_growth` is wrong, not the code. The toy's `TYPE_Q4_K` leaves the 128-wide `attn_q` as F32, so the growth is rightly 0: use `TYPE_Q8_0`. Then `Streams::next_chunk` must return `None` once between files, or the adapter stream reads on into the GGUF. Fix both (`fit_tests.rs`).
- **The release gate still passes a 40% drop if the new build wins one round.** `cellGate` needs every pair slower, so baseline `[99,100,101,100,100]` against `[60,60,60,60,102]` is `noisy` and exits 0. Accept a clear majority of slower rounds, or block `noisy` above a larger drop and use the recorded override.

Must fix, evaluation and promotion:

- **Routing still serves a model that lost.** `promotedArtifactIds` reads `latestForMany`, which no longer selects `record`, so the veto in `decidePromotion` never fires for routing or the artifact list. Store the server's recomputed decision at insert and read it there. The changed `latestForMany` test fixes the fault in place.
- **Every evaluation with a base is refused.** `localEvaluator.ts` needs fit plans, and the vendored add-on has no `fit`. The check is also wrong: it adds base and candidate, but each arm unloads before the next loads. Need the larger of the two plus what the chat engine holds, follow the plan's own `fits`, and define what happens without `fit`.
- **The server rejects the evaluator's own honest results.** The record counts all held-out rows and paired scores; the summary counts answered rows and unpaired scores. One failed row gives a 400, so the loss is never stored. Test the evaluator's output through `recordClientEval`.
- **A model can still be promoted without beating a control.** This happens when the base fails to load (`no-control`), or when an evaluation without a record follows a recorded loss. Tell "no base exists" from "the base did not run", and keep a loss until a newer record wins.
- **One shared row can still decide.** The 10-row limit checks each arm's own rows. Check `pairedRows`.
- **A second request removes the cancel.** It shares the first run's `AbortController`, gets `busy`, and clears it, so closing the panel stops nothing (`modelStudioPanel.ts`). The 30-minute webview timeout followed by a retry does the same.
- **`packages/bfi-node/index.d.ts` still declares `fit`, which the add-on lacks.** `SOURCE.json` names engine commit `a094dd9`, whose file has no `fit`. Restore that file and its hash, or vendor everything from one interface 5 build.

Should fix:

- Fit: with a draft, the adapter's bytes are counted twice (`Room::new` needs `weights + adapter_held`), and `paged ||` can answer `fits: true` with `needBytes` over `budgetBytes`. `held_bytes` is about half the real figure for reordered Llama-style adapters and for F16 adapters given without a folder.
- Gate: a failed llama.cpp or ik_llama.cpp download or build, or the prompt-length step after the gate, still blocks a release, and the override cannot help. Run only the two bfi builds when `gate` is on. Two gate runs from `main` can still cancel each other. Nothing tests the workflow changes.
- Evaluation: reasoning mode is not pinned; reworded answers pass the overlap check; `rowScores` are not checked against the summary; unknown keys inside `decisionLimits` and `generation` are accepted; a record with a base arm may leave out the base's id; cancelling waits for a load to finish; without an add-on the refusal names memory, not the missing engine.
- Fit plans in the extension: a definite engine refusal (a rejected `fit`) still becomes "no plan", and the estimate can say "fits".
- Size and reuse: `localEvaluator.ts` is now 580 lines and needs splitting. The 10-row and 0.02 limits exist twice. The extension version was not bumped.

Fixed since the first review: the gate blocks when every candidate run fails, covers prompt reading, compares only with published releases and records overrides; expert models are planned on a fixed machine; adapters use their own folder; a missing retrieval arm is not a win; the `queueMs` tests can fail; `bfi-node` shares one report helper (read, not measured again).

Not started or not found: item 7, the Qwen3.8-27B baseline; the template, context, sampling, budget and power fields of item 1; confirming winners on a second unseen split (item 3); GPU memory and the comparison with observed memory (item 5); active sequences, expert hit rate, I/O stalls and cancellation latency (item 6).

1. Pin model/artifact revision, hash, quantization, template, engine/backend build, hardware, context, sampling, reasoning/tool budgets, and power settings in each run manifest.
2. Compare identical weights and token IDs in interleaved same-job runs. Separate load, shader compilation, cold prefill, warm reuse, and decode. Report medians, spread, rejected samples, and hardware.
3. Use held-out repositories checked for training overlap. Set pass limits before evaluation. Compare base, retrieval, adapter, and combined models on paired tasks and confirm winners on unseen cases.
4. Store evaluations in separate versioned records linked by digest to artifact, base, adapter, template, dataset split, engine, and backend. Never mutate the immutable artifact manifest to append new measurements.
5. Replace the tenant `max(2 GiB, 2 × bytes)` heuristic with a fit plan covering base and adapter, F32 merge peaks, per-slot KV/recurrent state, scratch, drafts, resident/mapped expert pages, and GPU allocation (`packages/local-inference/src/tenantCatalog.ts:176`). Compare estimates with observed RSS/VRAM.
6. Extend metrics with queue time, total time, forwarded/cached tokens, active sequences, actual memory, expert hit rate and bytes/token, I/O stalls, cancellation latency, and errors. Keep `residentBytes` distinct and keep prompts out of telemetry.
7. Record the missing primary metric first: verified tasks/hour, quality, TTFT, decode, memory, and failures for Qwen3.8-27B Q8_0 on the reference PC, with thinking settings pinned.

**Exit:** a versioned baseline reports verified tasks/hour, quality, TTFT, decode, memory, and failures for every candidate. Created GGUF/LoRA models can be evaluated locally and promoted using predetermined gates.

The current Qwen LoRA experiment does **not** pass promotion. [Run 53068944252](https://github.com/SeanHogg/Builderforce.ai/actions/runs/53068944252) artifact `coding.json` records baseline 1/30, retrieval 2/30, adapter 2/30, and combined 3/30. Combined lost `milliseconds` against retrieval and `packed-byte` against baseline. Combined load rose from 1,335 ms to 1,686 ms and median latency from 1,846 ms to 2,841 ms. `decision.json` is `qualityDrop`, `published: false`. Retain it as a rejected-run record.

### P2 — Deliver Qwen4, then GLM-5.3-Flash

1. Pin the exact Qwen4 main GGUF and a llama.cpp build that runs it. Record baseline speed, memory, and Synapse task results on the reference PC.
2. Add a short design covering sequence state, sparse attention, residual branches, n-gram placement, tokenizer behavior, and backend capability reporting.
3. Prove DeltaNet + experts on `qwen35moe` before combining it with Qwen4's new modules.
4. Implement sparse attention, residual branches, n-gram storage, and required quant types as separate parity-tested changes.
5. Load through CLI and `BfiEngine`; verify every tool call in a turn and multi-turn reasoning behavior.
6. Profile matched workloads against llama.cpp and ik_llama.cpp. Optimize the largest measured cost first; assess MTP separately.
7. Reuse the applicable sparse-attention work for GLM-5.3-Flash, compare its mHC residual path before sharing residual code, then improve expert readahead and popular-expert retention.

**Done means:** full-model parity under existing rules, Synapse tool-calling passes, and recorded verified tasks/hour on the reference PC. GLM-5.3-Flash has a separate paged-performance acceptance gate.

### P3 — Scale and harden the architecture

- **Batching:** design independently of the Node migration. Measure 1, 2, and 4 clients, prove shared forwards with counters, and compare throughput and p95 latency against current interleaving. Cover a short request behind a long prompt, cancellation, deadlines, slot reclamation, and independent sampler state.
- **Output equivalence:** require bit-identical results for the same model, token IDs, backend, kernels, settings, and sampling sequence across single/batched and split/unsplit execution. Do not require CPU and GPU arithmetic to be identical.
- **Node migration:** move `bfi-node` to the shared runtime as a separate project. Investigate wasm numerical differences separately from that migration.
- **GPU:** improve ordinary shaders, submission/readback behavior, and profiling overhead before cooperative/matrix hardware paths. On the RTX 4050, matrix features gave llama.cpp 2.6× on prompts and no decode gain, while its remaining shader path was still about 3× faster than BFI. Measure the reference PC's Radeon separately.
- **LoRA:** reduce F32 merge expansion through runtime low-rank application or quantized merged weights, with parity and peak-memory gates. Validate WebGPU adapters on physical devices.
- **Formats and multimodal:** add missing quant types and architecture support according to selected artifacts. Keep full-model parity for families currently checked only on initial blocks.
- **Embeddings:** rebuild incompatible indexes alongside old versions, verify before swapping, and retain rollback. Never relabel or mix revisions.

**Exit:** four streams show real shared execution with better measured throughput/latency and no lost correctness cases. Node migration, GPU, LoRA, and embedding changes each have independent evidence.

### P4 — Make improvement continuous and releasable

- Run deterministic complexity and duplicate scans before and after changes; require zero new duplicate implementations.
- Change one variable per experiment and retain rejected runs and the previous configuration for rollback.
- Gate promotion on repeatable regressions over 5% in tracked metrics against a matched baseline, investigating noisy results before deciding.
- Automate quality and performance suites for long context, warm/cold agent loops, LoRA, paged MoE, single/four-agent workloads, Node, browser, and GPU.
- Complete signing and desktop updates through existing gap-register work; use OWN-G024, INF-G007, OWN-G060, OWN-G004, OWN-G057, COM-G038, and COM-G039 rather than duplicating them.

## Coordination and invariants

- **KIMI/engine scope:** server model management and tests, compatibility, expert paging, GPU, and server performance. Structured output is a separate change. Coordinate shared APIs and storage before moving code.
- **Codex/Synapse scope:** VSIX integration, Model Studio, evaluation, deterministic scans, and training orchestration. Coordinate changes to `packages/model-studio`, tenant fit, the client evaluator, `api/qwen-pilot`, and training workflows.
- **Desktop:** preserve `app/scripts/branding.mjs`, `build.mjs`, `welcome.mjs`, and `welcome.test.mjs`. Keep installer inputs, release tags, and version pins outside server work.
- **Commands and privacy:** preserve `builderforce.trainingCoach` with optional `offline`/`online`, `builderforce.newAiProject`, `builderforce.newSession`, `builderforce.selectProject`, the Agent World four-square action, and the coaching graduation-cap action. Offline panels have no tenant token, account bridge, or direct network access. Online advice requires consent and bounded numeric summaries; do not send rows, answers, paths, credentials, or weights to the coach.
- **Coach/trainer/target:** keep these roles separate. The GGUF coach's weights remain fixed; the statistical coach only estimates training parameters from bounded observations; the CPU container trains its separate target. Undo removes the corresponding observation.
- **CLI contract:** preserve `bfi run <absolute-gguf-path> <prompt> --raw --prefix-cache-mb 0`, greedy stdout, diagnostics on stderr, `--adapter`, `--metrics-json`, discovery, authentication, and the installed store. Version incompatible changes.
- **Execution:** coordinate before editing `crates/bfi-models/src/moe/`, `bench/`, or pipeline-owned `handlers/engine*`. Check remote main and live CI, commit only owned files, and avoid overlapping large-model runs on the reference PC.
- **Correctness:** preserve output equivalence across supported thread counts and execution splits. Change CPU/GPU kernels, layouts, AMX/thread rules, chat templates, or embedding revisions only with their own matched evidence and scope.
- **Branches and releases:** leave `bench/*`, `try/*`, `perf/*`, and `next/*` experiments and release workflows outside focused server changes.

## Review verification — 2026-12-31

A same-day recheck confirmed the P0 findings, repository counts, CI conclusions, LoRA rejection, model-card figures, and the compatibility table. It also corrected the family list, free-disk figure, Qwen3.5 reuse ratios, decode/prompt dates, RTX 4050 scope, LoRA/MoE limits, citations, Synapse snapshot, Flash-Next licence name, and GLM-5.3-Flash residual assumption. Those corrections are now in the sections above.

The recheck used engine checkout `743072c`, `origin/main` `3d8cd0b`, Synapse HEAD `6345097c5`, and installed `bfi 2026.12.35`. Full-model generation and coding benchmarks were still not rerun. An earlier note that an isolated browser fixture grew about 1.5% had no source in the Builderforce.ai tree and is omitted until a source is attached.

## P1 implementation and verification — 2027-01-01

**Status: implemented and verified locally. Interface-5 packaging and CI remain deferred by product choice.**

The P1 review findings are resolved: promotion recomputes and vetoes losing decisions, evaluation compares paired rows with floor/margin and cancellation, evaluation records are strict and digest-bound, dataset manifests load through the declared blob dependency, tenant fit uses the load-admission plan when the addon provides it, the release gate fails closed on insufficient evidence, and the duplicate gates are clean.

Verification completed:

- `cargo test -p bfi-store -p bfi -p bfi-engine -p bfi-runtime -p bfi-server`: all suites passed, including 140 `bfi-engine` tests and the LoRA merge-growth/adapter-boundary regressions.
- Release-gate tests: 58 passed. Inference duplicate scan: 0 → 0 (JS/TS, Rust, Python). Builderforce.ai duplicate scan: 1 → 0 (JS/TS, Rust, Python).
- Isolated VSIX verification: linked builds passed; 61 focused tests passed, including adapter memoization, local evaluation, fit reports, panel abort, and bridge timeout. Model Studio: 20 focused tests passed. Model artifact: 278 tests passed. API evaluation: 51 tests passed.
- Native smoke: 14 assertions passed with real Qwen3-0.6B Q8_0 and TLDR LoRA artifacts. `BfiEngine.fit`, base+adapter loading, greedy generation, and abort were exercised (`docs/bench/native-lora-smoke-2027-01-01.md`).
- Qwen3.8-27B Q8_0 baseline: fit 30.68 GB, pp512 2.363 tok/s, tg128 0.243 tok/s, load 198.8 s, resident 27.35 GiB, peak 36.89 GiB. Reduced agent-loop runs showed no prefix reuse. **Tasks/hour is explicitly unmeasured:** no deterministic coding task completed within the recorded token/time budgets at the template's default xhigh reasoning (`docs/bench/qwen38-27b-q8-baseline-2027-01-01.md`).

The VSIX worktree was removed after verification. The only type-check errors were four unrelated pre-existing `creation-canvas-contract/src/objectFootprint.ts` errors. Interface-4 vendored addons remain unchanged: exact fit is optional and the documented estimate fallback remains until an interface-5 CI build is re-vendored for every platform. The implementation and benchmark commits are on origin and their CI workflows are running; the final assessment update is local.
