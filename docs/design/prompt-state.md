# Prompt processing and recurrent state

## Choosing a model

A model file determines the architecture, vocabulary and chat template. Choose a file the target backend supports. Keep its tokenizer and any adapter tied to that checkpoint. Compare answer quality on the workload before comparing timing. A faster small model may fail the task.

The native host file loader accepts Mamba-1 GGUF with architecture `mamba`, standard projections, F32 convolution and A weights, and no dt/B/C RMS normalization. It accepts tied or separate output heads. Adapters, Mamba-2, Mamba-3 and streamed Node or browser loads of these files are outside this implementation. A base checkpoint without a chat template is suitable for raw text completion. The existing `qwen35` decoder uses gated delta layers and full attention. It exercises a different code path.

The [Mamba-1 reference fixture](https://huggingface.co/mradermacher/Mamba-130M-GGUF/tree/499448714df0a20b054780e9f3f86766810a7df7) is `Mamba-130M.f16.gguf`, SHA-256 `796c4b341055dc9cd9efd8ead79721be26dd288f82ef92c71bba2f145158b602`. Each layer retains a causal convolution tail and selective state for each channel. That takes `4 × layers × inner × (conv − 1 + state)` bytes, or 2,801,664 bytes per sequence on this fixture. Model weights, temporary work, snapshots, token IDs and logits are additional costs. A recurrent snapshot can resume only at its exact end.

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

Larger groups delay cancellation. The 4B model on EPYC reached a maximum delay of 248 ms with eight tokens after an abort requested 75 ms into a separate chat. The median limit was 250 ms. Larger groups exceeded the cancellation target. The loader reserves space for the prefix cache and temporary work. WebAssembly, drafts, adapters and expert models retain four-token polls. These results cover native CPU chat. They do not measure llama.cpp, WebLLM or GPU inference.
