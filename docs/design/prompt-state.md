# Prompt processing and recurrent state

## Choosing a model

A model file determines the architecture, vocabulary and chat template. Choose a file the target backend supports. Keep its tokenizer and any adapter tied to that checkpoint. Compare answer quality on the workload before comparing timing. A faster small model may fail the task.

The native file loader and the Node and browser CPU stream loaders accept Mamba-1 GGUF with architecture `mamba`, standard projections, F32 convolution and A weights, and no dt/B/C RMS normalization. They accept tied or separate output heads. Mamba adapters, Mamba-2, Mamba-3 and Mamba on WebGPU remain unsupported. A base checkpoint without a chat template is suitable for raw text completion. The existing `qwen35` decoder uses gated delta layers and full attention. It exercises a different code path.

The [Mamba-1 reference fixture](https://huggingface.co/mradermacher/Mamba-130M-GGUF/tree/499448714df0a20b054780e9f3f86766810a7df7) is `Mamba-130M.f16.gguf`, SHA-256 `796c4b341055dc9cd9efd8ead79721be26dd288f82ef92c71bba2f145158b602`. Each layer retains a causal convolution tail and selective state for each channel. That takes `4 × layers × inner × (conv − 1 + state)` bytes, or 2,801,664 bytes per sequence on this fixture. Model weights, temporary work, snapshots, token IDs and logits are additional costs. A recurrent snapshot can resume only at its exact end.

For `BfiEngine.contextFor` use the CPU backend, set `kvHeads` and `headDim` to zero and set `recurrentLayers` equal to `layers`. For this fixture each of the 24 layers keeps 116,736 bytes. When the fixed state fits the sequence budget, the whole trained context is available. Below 2,801,664 bytes the prediction is zero and the load fails with `cpu_memory_exceeded`. The host memory ceiling still applies to the entire model.

## Chat prefix reuse

The same loaded BfiEngine can keep the previous completion in the runner. The prefix cache still checks tokens and selects the longest valid hit. When the selected snapshot is the untouched live sequence, chat can skip rebuilding or transferring those rows. Embedding, mutable access, restoring another conversation, paged hits and evictions remove or bypass that shortcut. Reuse lasts for the lifetime of the loaded model. No prompts or state are written to disk. Keep separate engines for separate trust boundaries.

Rust callers that accessed the fields on `Loaded` should use `model()`, `prefix()`, `model_mut()` or `prefix_mut()`. Mutable access invalidates the live marker. The JavaScript API is unchanged.

## CPU chat groups

[Seven interleaved runs per case](https://github.com/SeanHogg/builderforce-inference/actions/runs/52816804500) compared a four-token group with the proposed native Qwen3 Q4_K_M groups. The first visible text arrived sooner in every measured default case at 122 and 466 tokens. The test disables prefix caching and requests 16 greedy tokens. First text includes the first nonempty reasoning or content chunk. The table gives medians for 466 actual prompt tokens. Rates are tokens per second. Each pair compares the same weights, machine, thread count and greedy request.

| CPU and threads | Model | Group | First text, ms | Prompt | Decode | Peak RSS, MiB |
| --- | --- | --- | --- | --- | --- | --- |
| EPYC 9V74 × 2 | 0.6B | 32 | 4016 → 2484 | 116.16 → 187.90 | 45.19 → 45.04 | 645 → 653 |
| EPYC 9V74 × 2 | 1.7B | 16 | 9873 → 6508 | 47.22 → 71.65 | 23.04 → 23.27 | 1357 → 1361 |
| EPYC 9V74 × 2 | 4B | 8 | 23769 → 19725 | 19.61 → 23.63 | 10.36 → 10.25 | 2719 → 2704 |
| Neoverse N2 × 4 | 0.6B | 32 | 2163 → 1272 | 215.86 → 367.63 | 66.57 → 67.33 | 650 → 662 |
| Neoverse N2 × 4 | 1.7B | 16 | 5103 → 3168 | 91.40 → 147.29 | 34.78 → 34.37 | 1371 → 1371 |
| Neoverse N2 × 4 | 4B | 8 | 12430 → 9383 | 37.50 → 49.69 | 17.97 → 17.68 | 2692 → 2708 |

Larger groups delay cancellation. The 4B model on EPYC reached a maximum delay of 248 ms with eight tokens after an abort requested 75 ms into a separate chat. The median limit was 250 ms. Larger groups exceeded the cancellation target. The loader reserves space for the prefix cache and temporary work. WebAssembly, drafts, adapters and models with all experts in memory retain four-token polls. With experts read from disk the groups are long, and a stop ends one while it runs ([moe.md](moe.md)). These results cover native CPU chat. They do not measure llama.cpp, WebLLM or GPU inference.

## Long prompts and memory

[The first 2,050-token test](https://github.com/SeanHogg/builderforce-inference/actions/runs/52821926723) found that Qwen3 0.6B with 32-token groups increased median peak RSS by 55 MiB on x64 and 82 MiB on ARM64. [Smaller groups](https://github.com/SeanHogg/builderforce-inference/actions/runs/52824722026) also exceeded the 32 MiB allowance on at least one host. [Reserving the entire prompt immediately](https://github.com/SeanHogg/builderforce-inference/actions/runs/52827228260) improved completed chat memory but increased early cancellation memory.

The small model now fills the initial 256 rows first. After polling for cancellation it reserves the remaining prompt and up to 16 more rows for decode, within the model context. Longer replies grow normally. This applies to fresh native CPU chat prompts on the smallest eligible tier. A resumed sequence keeps its usual allocation policy.

[Seven interleaved comparisons](https://github.com/SeanHogg/builderforce-inference/actions/runs/52829191182) measured the delayed reservation against four-token groups and immediate reservation. For Qwen3 0.6B Q4_K_M, the table compares baseline and delayed reservation at 2,050 prompt tokens with 16 greedy output tokens. Final prompt logits matched bit for bit and streamed answers matched. Median peak RSS on a separate early abort increased by less than 5 MiB on both hosts. The peak RSS ranges for completed requests overlap. Windows commit and GPU memory were outside this test.

| CPU and threads | First text ms, median (range) | Prompt t/s | Decode t/s | Median peak RSS MiB |
| --- | --- | --- | --- | --- |
| Xeon 6975P-C × 2 | 22123 (21961–22848) → 10104 (10005–10180) | 92.68 → 202.96 | 23.33 → 23.01 | 1026.5 → 997.2 |
| Neoverse N2 × 4 | 16562 (16447–17010) → 10141 (10051–10171) | 123.82 → 202.27 | 27.55 → 28.38 | 1007.2 → 978.4 |

Qwen3 1.7B at 16 tokens per group passed the initial 2,050-token test without a reservation change. On EPYC 9V74 with two threads, median prompt and decode rates moved from 38.31 and 15.26 to 57.83 and 15.44 tokens/s. On Neoverse N2 with four threads, rates moved from 69.74 and 20.34 to 108.32 and 20.44 tokens/s. There is no 2,050-token result for 4B.

## Repeated work

The [live-cache comparison](https://github.com/SeanHogg/builderforce-inference/actions/runs/52817587094) alternated seven pairs on an EPYC 7763 with two threads. For Qwen3 0.6B Q8, first text on a 2,013-token replay fell from 185 ms to 97 ms. Its 2,038-token follow-up fell from 767 ms to 720 ms. Initial chat timings and peak RSS ranges overlapped. All six sampler-logit hashes matched. Qwen3.5 restored the replay from cache and recomputed the entire follow-up.

On a hybrid model, a chat template can change the previous assistant preamble when a generated answer becomes history. Even a small edit there can prevent reuse of a long prompt. On the CPU, when at least one block remains before the last 32 new tokens, prefill can save one additional whole checkpoint on a group boundary. It requires room for four copies of that checkpoint in the unused portion of the prefix budget. Later snapshots still use the normal eviction policy.

The [checkpoint comparison](https://github.com/SeanHogg/builderforce-inference/actions/runs/52823012397) alternated three pairs per host on Qwen3.5 0.8B Q8 with a 1 GiB prefix budget. The fixed follow-up reused 1,984 of 2,042 tokens instead of zero. Prompt IDs, greedy IDs, text and finish reason matched across revisions. Timings end at the first visible content. Peak memory covers the initial request, replay and follow-up in a fresh Node process.

| CPU and threads | Baseline, median (range) ms | Checkpoint, median (range) ms | Added median peak RSS |
| --- | --- | --- | --- |
| Xeon Platinum 8573C × 2 | 41417 (41382–41451) | 1279 (1277–1285) | 67 MiB |
| Neoverse N2 × 4 | 15539 (15472–15749) | 526 (519–529) | 65 MiB |

This is a gain for a follow-up with an unchanged long prefix. A different initial request still needs full prefill. On the same two hosts the change to median replay time was below 1 ms.

## Model controls

The [first control pass](https://github.com/SeanHogg/builderforce-inference/actions/runs/52818115045) pinned Qwen3.5 0.8B Q8 and SmolLM2 135M Instruct Q8. Both x64 and ARM64 returned the same exact-match scores. Qwen3.5 passed configuration recall and a JavaScript edit but missed a one-word constraint. SmolLM2 was faster and smaller, and missed all three strict checks. It included the correct port in a longer sentence. These checks do not establish a general model ranking.

The [second pass](https://github.com/SeanHogg/builderforce-inference/actions/runs/52822343856) adds Mamba-1 independently. On x64, the F16 reference matched llama.cpp b13628 on all prompt IDs and all 96 greedy tokens across prose, code and multibyte inputs. The maximum absolute difference across 960 compared log probabilities was 0.000283 or less. This measures agreement between implementations on the same weights.

The [replay scripts and fixture pins](https://github.com/SeanHogg/builderforce-inference/tree/754566d/scripts/hybrid-p1) compare `dc8f043` and `0f6ebaa` within each second-pass timing job. Later checkpoint and reservation changes have separate comparisons above. Across seven rounds per host, the Qwen3.5 prompt and decode ranges overlapped. Both controls returned their original scores. The Mamba file passed bitwise single-token, batched, split and checkpoint-restore tests on both hosts.

| CPU and threads | Qwen3.5 prompt t/s before → after | Qwen3.5 decode t/s before → after | Mamba prompt t/s | Mamba decode t/s | Mamba load ms | Mamba peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- |
| EPYC 9V74 × 2 | 213.07 → 216.17 | 39.85 → 39.74 | 49.84 | 34.07 | 172 | 522 |
| Neoverse N2 × 4 | 281.39 → 278.43 | 74.83 → 74.31 | 94.64 | 69.63 | 130 | 520 |

Prompt rates use 2,048 tokens. Greedy decode uses 64 tokens after a separate short input. The native baseline could not load Mamba. Its F16 weights and the Q8 instruction models serve different tasks, so the table supplies a starting measurement for Mamba and a regression check for Qwen3.5.
