# bfi CLI 2026.12.35

This release includes the standalone CLI, which runs on the CPU unless you ask for the GPU, the bf-context local code search service and Teach-once helpers for Windows and macOS. The binaries are unsigned. Verify each download against SHA256SUMS. For BuilderForce Desktop, use the latest v-series release.

## Changes since 2026.12.34

The CLI already loaded Mamba-1 files. Now `@seanhogg/bfi-node` and `@seanhogg/bfi-web` can stream the same GGUF weights on the CPU. Select `backend: "cpu"` and check for `mamba` in `BfiEngine.support()` under `backends.cpu.architectures`. Mamba adapters, Mamba-2, Mamba-3 and GPU execution of Mamba remain unsupported.

Mamba-1 keeps a fixed state per sequence. The 130M F16 checkpoint needs 2,801,664 bytes for that state in addition to weights and working memory. A smaller sequence budget cannot shorten the state. With the [recurrent shape](https://github.com/SeanHogg/builderforce-inference/blob/bfi-v2026.12.35/docs/design/prompt-state.md#choosing-a-model) supplied, `contextFor` predicts zero if the state does not fit, and `load` reports `cpu_memory_exceeded`.

## Changes in 2026.12.34

For mixture-of-experts models with all experts in memory, the Node CPU backend can process up to 512 prompt tokens per pass when memory allows. Browser passes stay at four tokens. This changes prompt processing and leaves the context limit and prefix cache unchanged.

## Changes in 2026.12.33

- **Models larger than your PC's memory now run.** This works for mixture-of-experts models, which use only a few of their experts for each token. bfi leaves the experts in the file, reads them when a token needs them and keeps the ones used most in memory. On a Ryzen 7 7735HS with 62.8 GiB of memory and an NVMe drive, GLM 4.5 Air Q4_K_M (73 GB) generates 0.9 to 1.2 tokens per second, and the first token of a short prompt comes about 25 seconds after a load. That suits work that can wait, not a chat. See [Models larger than memory](https://github.com/SeanHogg/builderforce-inference#models-larger-than-memory).
- **Mixture-of-experts families:** `qwen3moe` (Qwen3 30B-A3B), `glm4moe` (GLM 4.5 Air) and `deepseek2` (DeepSeek V2, GLM 4.7 Flash). Qwen3 30B-A3B and GLM 4.5 Air have run at full size. `deepseek2` has been compared with llama.cpp on the first three blocks of real models only. They run on the CPU.
- **Memory is chosen for you.** bfi uses what is free less 2 GiB. While such a model is loaded, bfi gives memory back within a few seconds when other programs need it, and takes it again later. Set `BFI_EXPERT_MEMORY` to a size such as `24GiB` to choose yourself. On macOS the system reports too much free memory, so set a size there if the Mac starts to swap.
- **Models in several files** (`name-00001-of-00003.gguf`) are one model in `bfi pull`, `bfi ls`, `bfi run` and `bfi rm`.
- A conversation takes memory as it grows, instead of all of it at the start.
- `bfi` also reads `Q5_0` weights, and Mamba-1 models from a file.
- `bfi run` now chats. It puts what you say through the model's chat template, as `bfi serve` does, and prints the answer as it is generated. It samples at temperature 0.8, so two runs can differ. Without a prompt it keeps the conversation: each message is sent with the earlier ones, and `/clear` starts a new one. Before, the model got the bare text, so chat models rambled. `bfi run --raw` gives the model the exact text and decodes greedily, as before. Add it to scripts that compare outputs or count prompt tokens.

## Changes in 2026.12.31

- The CLI can run Qwen3 models on the GPU when you ask for it. See [GPU support in the CLI](#gpu-support-in-the-cli). The default stays the CPU, which can be the faster of the two: on a Ryzen 7 7735HS with integrated Radeon graphics, Qwen3 0.6B Q4_K_M generated 29.9 tokens per second on the CPU and 8.5 on the GPU. That is one run of each, and the only physical GPU tried so far.
- When a chat runs out of GPU memory in the Node or browser engine, the request now fails with `gpu_out_of_memory`. Before, the reply could turn into garbage text. A finished reply that cannot be cached is still returned, and `prefixCacheError` says why.
- When several chat engines share a GPU in one process, a GPU error now reaches the engine that caused it.
- A model store whose `tenant` folder is a link to another place, for example another drive, is now read like any other.

No embedding revision changes in either release.

## Tune CPU threads for a local model

Run `bfi tune Qwen3-0.6B-Q4_K_M.gguf` with a local GGUF path or an installed model name. Close other heavy workloads first. Clear `BFI_THREADS` and `RAYON_NUM_THREADS` before tuning. The release binaries need no `BFI_BACKEND` for this; if yours names a GPU or is `fastest`, clear it or set it to `cpu`. A build from source with the `cuda`, `rocm`, `metal` or `vulkan` feature needs `BFI_BACKEND=cpu` for tuning and use.

The CLI rotates between the default thread count, half that count rounded up and one thread for three rounds. Each trial starts a fresh process and requests 64 generated tokens. A lower count must beat the default's entire decode range and improve median decode by over 5%. Median prompt throughput, time to first token and resident bytes must each stay within 5% of the default or improve. The tool rejects short generations and differing output text. Resident bytes cover weights and the prefix cache. Peak process memory is measured separately in the benchmark report.

Plain CPU `bfi run` automatically checks the saved observations in `~/.builderforce/cpu-tuning` against the CPU, engine settings, executable and model file metadata. Explicit thread settings take precedence. Adapter, speculative decoding and custom prefix-cache runs bypass calibration. The server, Node addon and browser keep their own thread policies.

## GPU support in the CLI

Set `BFI_BACKEND=gpu` to run a Qwen3 model on the GPU, through Metal on macOS and Vulkan on Windows and Linux. Its weight matrices must be Q1_0, Q8_0, F16, F32, Q4_K or Q6_K. Without `BFI_BACKEND` the CLI stays on the CPU. A GPU asked for by name that is not there is an error, never a silent run on the CPU. If it is lost while `bfi serve` answers, every later request returns an error until you restart the server.

Set `BFI_BACKEND=fastest` to let the CLI measure. The first load of a model times a short prompt and a few generated tokens on the CPU and the GPU, and takes the GPU only when a typical request would run at least 1.15 times as fast there. The speeds are kept in `~/.builderforce/device-choice.json`, or the file `BFI_DEVICE_CACHE` names, and measured again after an update of bfi or the GPU driver. A model the GPU cannot run stays on the CPU. After the GPU runs out of memory while loading a model, or is lost, that model uses the CPU for 24 hours; after two attempts in a row that ended bfi, until `--reprobe` or an update. If a GPU that `fastest` chose is lost while `bfi serve` answers, that request fails and the next one loads the model on the CPU. `--reprobe` measures a model again. Use it for one start, and leave it out of a service's command.

At each load the CLI says which device it uses and why, and which features you asked for are off there. `/api/ps` reports `device`, `adapter`, `deviceReason` and `features`. `/health`, which needs no key, reports `device` only. `bfi ps` has a new last column, WHY. The `timings` of a response and `--metrics-json` add `device`, `gpuBusyMs` and `gpuPeakBytes`. A figure that was not measured is `null`.

`bfi bench --metrics-json` reports plain decode only, and now refuses `--spec-lookup` and `--draft-model` instead of ignoring them. `bfi bench-agent` names the device of each mode and stops when the two modes run on different devices.

## Native GPU support for packed Qwen3 in the Node addon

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
