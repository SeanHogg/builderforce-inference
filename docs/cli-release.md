# bfi CLI 2026.12.30

This release includes the standalone CPU CLI, the bf-context local code search service and Teach-once helpers for Windows and macOS. The binaries are unsigned. Verify each download against SHA256SUMS. For BuilderForce Desktop, use the latest v-series release.

## Changes since December 29

On supported x86 CPUs, BFI now uses AVX2 for multi-row attention, softmax, SwiGLU and activation quantization. Eligible Intel AVX-VNNI processors can use grouped K-quant weights. Multi-row attention checks the full stride range before reading a value. See the [Core Ultra 7 165H measurements](https://github.com/SeanHogg/builderforce-inference/blob/bfi-v2026.12.30/docs/bench/core-ultra-165h-windows-2026-12-29.md) for the tested models and limits.

The release includes NOTICE.md. The native GPU backend remains opt-in for packed Qwen3. During native GPU chat on Windows, Qwen3 models with at least three billion parameters and Q4_K or Q6_K layer weights now yield to the host after at most eight prompt tokens to limit queued GPU work. The context limit is unchanged. No embedding revision changes in this release.

## Tune CPU threads for a local model

Run `bfi tune Qwen3-0.6B-Q4_K_M.gguf` with a local GGUF path or an installed model name. Close other heavy workloads first. Clear `BFI_THREADS` and `RAYON_NUM_THREADS` before tuning. On GPU-capable CLI builds, set `BFI_BACKEND=cpu` for tuning and use.

The CLI rotates between the default thread count, half that count rounded up and one thread for three rounds. Each trial starts a fresh process and requests 64 generated tokens. A lower count must beat the default's entire decode range and improve median decode by over 5%. Median prompt throughput, time to first token and resident bytes must each stay within 5% of the default or improve. The tool rejects short generations and differing output text. Resident bytes cover weights and the prefix cache. Peak process memory is measured separately in the benchmark report.

Plain CPU `bfi run` automatically checks the saved observations in `~/.builderforce/cpu-tuning` against the CPU, engine settings, executable and model file metadata. Explicit thread settings take precedence. Adapter, speculative decoding and custom prefix-cache runs bypass calibration. The server, Node addon and browser keep their own thread policies.

## Native GPU support for packed Qwen3

In `@seanhogg/bfi-node`, select `BfiEngine.create({ backend: 'webgpu' })` to try dense Qwen3 models containing Q4_K and Q6_K matrices, including Q4_K_M. The native addon uses Vulkan on Windows and Linux and Metal on macOS. Device buffer limits apply. Auto keeps these models on CPU and reports `gpu_opt_in` when GPU execution is available. Browser GPU format support is unchanged.

In the [Windows Ryzen and Radeon measurements](https://github.com/SeanHogg/builderforce-inference/blob/bfi-v2026.12.29/docs/bench/ryzen-2026-12-28.md), tuning retained the eight-thread default for all three Qwen3 sizes. Packed reads improved native GPU decode over the previous experimental GPU build. CPU chat still had higher median throughput on that machine. These results do not establish a general speed multiplier over llama.cpp.

## Chat template compatibility

A template can refuse a conversation. If the original render succeeds, bfi keeps its exact output. When the template explicitly raises an exception, bfi retries once within the same resource limits. It combines neighbouring turns and labels system and tool text, including tool call names and arguments. On a successful retry, the answer includes `"prompt_folded": true` alongside usage. For streams, read the final OpenAI JSON chunk before `[DONE]`, the Anthropic `message_delta`, or the JSON line with `"done": true`.

If the template refuses again, `bfi serve` returns HTTP 400 with `prompt_refused` and the first reason. Clients should change the conversation before retrying. A template can also silently omit tools. In [the three conversation probes](https://github.com/SeanHogg/builderforce-inference/actions/runs/51971038960), the tested Llama, Llama SentencePiece, Gemma 3 and Phi-3 templates omitted the offered tools. The TinyMistral base file had no template. Qwen3, Qwen3.5 and both Bonsai 2 templates rendered them.

## Embedding indexes

Embedding revisions are unchanged since 2026.12.26. Bonsai 4B and other models
using the general recipe keep `r4` on native hosts and `r4-web` in the browser.
Qwen3-Embedding 0.6B keeps `r3` and `r3-web`. Existing indexes with the correct
model and host revision need no migration.

If upgrading from `r2`, update the host's accepted revisions together with the engine. Re-embed the original
texts into a separate index for each model, host and revision. While rebuilding, use
keyword search or keep the old engine paired with its old index. Switch queries and
stored vectors together. Never relabel `r2` vectors or copy them into the new index.

Keep separate native indexes for `bfi-node` and `bf-context` or `bfi serve`.
For Bonsai, the addon caps input at 1,024 tokens while the other native hosts use
the model context limit. Longer texts can produce different vectors even at `r4`.

In the [28-text Bonsai comparison](https://github.com/SeanHogg/builderforce-inference/actions/runs/51986434660)
against `6205b6c`, the minimum cosine was 0.99990944 on x64 and 0.99985919 on ARM64
(Neoverse N2, “mark after a token”). Reusing `r2` required at least 0.9999 on both.

## Local model support

The CPU engine accepts compatible LoRA adapters for Qwen3, Qwen3.5, Llama, Gemma 3 and Phi-3. A rejected adapter produces HTTP 422. For code search, Qwen3-Embedding 0.6B requires Q8_0 weights and uses a 1,024-token limit including the end token. Native revision `r3` and browser revision `r3-web` need separate indexes. The app controls when to switch its default.
