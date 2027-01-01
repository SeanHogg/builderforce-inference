# builderforce-inference

> Part of [Builderforce open source](https://builderforce.ai/open-source): the MIT projects Builderforce.ai is built on.

Run open models on your own machine, and give coding agents fast local code context. Rust, MIT.

| What | Use it for | Start here |
|---|---|---|
| `bfi` | CLI and local server with OpenAI, Anthropic and Ollama APIs | [Install](#install) |
| [`@seanhogg/bfi-node`](crates/bfi-node/README.md) | The engine inside a Node process, on CPU or native GPU | [README](crates/bfi-node/README.md) |
| [`@seanhogg/bfi-web`](crates/bfi-web/README.md) | The engine in a browser, on WebGPU or CPU | [README](crates/bfi-web/README.md) |
| `bf-context` | Code search, repo maps and prompt compression over loopback | [Commands](#bf-context-commands) |
| BuilderForce Desktop | Desktop app with the engine built in | [BuilderForce Desktop](#builderforce-desktop) |

See [prompt processing and recurrent state](docs/design/prompt-state.md) for Mamba-1 support, prefix reuse and CPU chat measurements.

The CPU engine loads `mamba` (Mamba-1 on CPU, including Node and browser streams), `qwen3`, `qwen35`, `llama`, `gemma3`, `phi3`, `qwen3moe`, `glm4moe` and `deepseek2` GGUF files (`glm4moe` and `deepseek2` are compared with llama.cpp on the first three blocks of real models). Llama 3.1+ and
long-context Phi-3 RoPE scaling are refused for now. It reads tensors in `F32`, `F16`, `BF16`, `Q4_0`,
`Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and the 1-bit and ternary Bonsai types, which covers the
`Q4_K_M` files of these families whose headers were checked.
`Q5_0` tensors are held in memory as `Q8_0`, with the same values and 1.5 times the bytes. Not read yet: `Q4_1`, `Q5_1`
(in the `Q5_K_M` file of DeepSeek V2 Lite, for example), `Q2_K`, `Q3_K` and the `IQ` types. The engine status and Ollama import details are
in the [native engine specification](docs/PRD-native-engine.md).

## BuilderForce Desktop

BuilderForce Desktop is built from the Code-OSS build recipe in [`app/`](app/). It ships the Builderforce extension unchanged, plus the `bfi` binary. The [build and release instructions](app/README.md) cover the desktop package.

- Local models run with `bfi serve`, which the Builderforce extension starts and discovers through `~/.builderforce/bfi.json`. The extension can also run models in-process through `@seanhogg/bfi-node`.
- The extension discovers the loopback code-context service through `~/.builderforce/desktop.json`, written by `bf-context serve`.

## Performance

**On server CPUs, bfi was the fastest engine in 18 of the 20 tests below**, with 1 tie and 1 win for ik_llama.cpp.
**On desktop CPUs, bfi generated text faster than llama.cpp in 5 of the 6 tests below**, with 1 tie.

All figures are median tokens per second on the CPU. The winner column gives the winner's speed divided by
the next engine's. A tie means the measured ranges overlap.

### Generating text on server CPUs

Fixed-token decode (tg128), 7 interleaved rounds, 2026-12-26, bfi `194ced52` against the official
llama.cpp b13628 build and ik_llama.cpp `4b410dc`.

| CPU (threads) | Model | bfi | llama.cpp | ik_llama.cpp | Winner |
|---|---|---:|---:|---:|---|
| Xeon 6975P-C (2) | Qwen3-0.6B Q4_K_M | 65.77 | 39.26 | 27.30 | **bfi, 1.68×** |
| Xeon 6975P-C (2) | Qwen3-0.6B Q8_0 | 49.64 | 47.51 | 36.68 | Tie: bfi, llama.cpp |
| Xeon 6975P-C (2) | Qwen3-1.7B Q4_K_M | 25.21 | 16.22 | 10.64 | **bfi, 1.55×** |
| Xeon 6975P-C (2) | Qwen3-4B Q4_K_M | 11.28 | 7.89 | 4.98 | **bfi, 1.43×** |
| Xeon 6975P-C (2) | Bonsai-1.7B Q1_0 | 51.53 | 19.25 | 18.27 | **bfi, 2.68×** |
| Neoverse N2 (4) | Qwen3-0.6B Q4_K_M | 107.16 | 81.43 | 62.12 | **bfi, 1.32×** |
| Neoverse N2 (4) | Qwen3-0.6B Q8_0 | 96.70 | 82.61 | 79.91 | **bfi, 1.17×** |
| Neoverse N2 (4) | Qwen3-1.7B Q4_K_M | 44.62 | 34.41 | 24.28 | **bfi, 1.30×** |
| Neoverse N2 (4) | Qwen3-4B Q4_K_M | 20.19 | 16.60 | 10.96 | **bfi, 1.22×** |
| Neoverse N2 (4) | Bonsai-1.7B Q1_0 | 45.97 | 35.37 | 31.68 | **bfi, 1.30×** |

### Reading prompts on server CPUs

Exactly 512 tokens, in a separate run of 7 rounds with the same engine versions.

| CPU (threads) | Model | bfi | llama.cpp | ik_llama.cpp | Winner |
|---|---|---:|---:|---:|---|
| Xeon 8573C (2) | Qwen3-0.6B Q4_K_M | 403.37 | 236.89 | 396.90 | **bfi, 1.02×** |
| Xeon 8573C (2) | Qwen3-0.6B Q8_0 | 482.22 | 150.31 | 463.85 | **bfi, 1.04×** |
| Xeon 8573C (2) | Qwen3-1.7B Q4_K_M | 162.46 | 90.29 | 168.78 | ik_llama.cpp, 1.04× |
| Xeon 8573C (2) | Qwen3-4B Q4_K_M | 69.80 | 34.97 | 66.16 | **bfi, 1.06×** |
| Xeon 8573C (2) | Bonsai-1.7B Q1_0 | 199.36 | 35.10 | 53.07 | **bfi, 3.76×** |
| Neoverse N2 (4) | Qwen3-0.6B Q4_K_M | 468.10 | 142.94 | 297.76 | **bfi, 1.57×** |
| Neoverse N2 (4) | Qwen3-0.6B Q8_0 | 475.84 | 169.85 | 322.97 | **bfi, 1.47×** |
| Neoverse N2 (4) | Qwen3-1.7B Q4_K_M | 194.97 | 78.24 | 115.83 | **bfi, 1.68×** |
| Neoverse N2 (4) | Qwen3-4B Q4_K_M | 75.35 | 30.33 | 45.20 | **bfi, 1.67×** |
| Neoverse N2 (4) | Bonsai-1.7B Q1_0 | 206.11 | 101.90 | 78.58 | **bfi, 2.02×** |

Ranges and method: [CPU comparison](docs/bench/three-engine-ci-2026-12-26.md).

### Generating text on desktop CPUs

Fixed-token decode (tg128) against the official llama.cpp b13628 build on Windows, CPU only.

| CPU (threads) | Model | bfi | llama.cpp | Winner |
|---|---|---:|---:|---|
| Core Ultra 7 165H (16) | Qwen3-0.6B Q4_K_M | 118.63 | 81.08 | **bfi, 1.46×** |
| Core Ultra 7 165H (16) | Qwen3-1.7B Q4_K_M | 46.84 | 32.25 | **bfi, 1.45×** |
| Core Ultra 7 165H (16) | Qwen3-4B Q4_K_M | 23.17 | 14.97 | **bfi, 1.55×** |
| Ryzen 7 7735HS (8) | Qwen3-0.6B Q4_K_M | 72.74 | 62.99 | **bfi, 1.15×** |
| Ryzen 7 7735HS (8) | Qwen3-1.7B Q4_K_M | 28.06 | 26.10 | Tie: bfi, llama.cpp |
| Ryzen 7 7735HS (8) | Qwen3-4B Q4_K_M | 12.08 | 7.96 | **bfi, 1.52×** |

Full results, including prompt reading: [Core Ultra](docs/bench/core-ultra-165h-windows-2026-12-29.md) and
[Ryzen](docs/bench/ryzen-2026-12-28.md).

### Reusing a prompt

When an agent resends a 2,111-token prompt with 28 new tokens, bfi reads only the 28. That made the first
token arrive **34× sooner than without reuse**: 2.11 s instead of 72.6 s (Qwen3-0.6B Q4_K_M, median of 3
rounds on a heavily loaded Ryzen 7 7735HS, commit `6731586`).
[Agent-loop results](docs/bench/workload-agent-loop-2026-12-23.md)

Open performance work is in the [roadmap](https://github.com/SeanHogg/Builderforce.ai/blob/main/ROADMAP.md) under INF-G026.

Measure your own machine with `bfi bench <model>` and `bfi bench-agent <model>`.
All reports: [docs/bench](docs/bench).

## Install

### BuilderForce Desktop (recommended)

Download BuilderForce Desktop for Windows, macOS (Apple silicon or Intel) or Linux (.deb) from the
[latest release](https://github.com/SeanHogg/builderforce-inference/releases/latest), or from
[builderforce.ai](https://builderforce.ai). BuilderForce Desktop is Builderforce in one desktop app, with local models
built in: every installer carries the `bfi` engine, so there is nothing else to install.

### The `bfi` CLI on its own

For a headless machine, a server, or your own tools. Each CLI release is tagged `bfi-v<version>` on the
[releases page](https://github.com/SeanHogg/builderforce-inference/releases) and carries one binary per
platform plus `SHA256SUMS`:

| Platform | Asset |
|---|---|
| Windows x64 | `bfi-x86_64-pc-windows-msvc.exe` |
| macOS Apple silicon | `bfi-aarch64-apple-darwin` |
| macOS Intel | `bfi-x86_64-apple-darwin` |
| Linux x64 | `bfi-x86_64-unknown-linux-gnu` |

```sh
# Check the download, then put it on your PATH as `bfi`.
sha256sum --ignore-missing -c SHA256SUMS       # macOS: shasum -a 256 --ignore-missing -c SHA256SUMS
chmod +x bfi-x86_64-unknown-linux-gnu && mv bfi-x86_64-unknown-linux-gnu ~/.local/bin/bfi
```

The release binaries run on the CPU unless you [ask for the GPU](#cpu-or-gpu). They are not
code-signed yet, so macOS Gatekeeper and Windows SmartScreen ask before the first run. Or build
from source (Rust stable); `--features webgpu` adds the GPU support the release binaries have:

```sh
cargo install --git https://github.com/SeanHogg/builderforce-inference bfi --features webgpu
```

### Quick start

```sh
bfi fit prism-ml/Bonsai-8B-gguf:Q1_0    # will it fit this machine? Reads only the GGUF header
bfi pull prism-ml/Bonsai-8B-gguf:Q1_0   # resumable download, sha256-verified
bfi serve                               # prints the address it bound
```

`bfi serve` asks for port 11434 and takes the next free port when that one is taken (for example by
Ollama). The port it actually bound is printed and written to `~/.builderforce/bfi.json`
(`{port, pid, version, token}`); tools should read it from there rather than assume 11434.
`bfi ls` lists installed models; `GET /v1/models` names them as the API expects.

A large model may come in several files (`name-00001-of-00003.gguf` and so on). It is one model
everywhere: `bfi pull` downloads and checks every part, `bfi ls` lists it as `name` at its whole size,
and `bfi rm name` removes all of them. To open one by path, give the first part. When several models
have the same name, `bfi ls` shows the path of each and which one `bfi run name` loads, and
`bfi rm name` removes none: `bfi run` or `bfi rm` the path of one.

### CLI

```sh
bfi pull <repo[:quant]|alias>            # resumable Hugging Face download, sha256-verified
bfi run <model> [prompt] [--metrics-json] [--raw] # terminal chat; one-shot with a prompt
bfi serve [--port N] [--auth] [--models-dir DIR] [--allow-model-writes]
bfi ps [--port N]                        # loaded models, device and why, memory, last tok/s
bfi fit <model> [--ctx N] [--json] [--draft-model M]
bfi ls                                   # installed models, tenant models with provenance
bfi rm <model>
bfi tune <model>
bfi bench <model> [--pp N] [--tg N] [--metrics-json]
bfi bench-agent <model> [--prefix-tokens N] [--turns N] [--gen N] [--only reuse|cold] [--dump-prompts FILE]
bfi bench-kernel [--gguf FILE | --dtype pq2|ptq1|q1_0|q8_0|q4_k|q5_k|q6_k --n-out N --n-in N] [--iters N] [--tokens N] [--prefill N]
bfi import-ollama [--ollama-dir DIR]     # link Ollama's GGUF blobs into the store, no re-download
```

`run`, `serve`, `bench` and `bench-agent` also take the [engine options](#bfi-engine-options).

`bfi run` puts what you say through the model's chat template and samples as `bfi serve` does for
a request that names no sampling: temperature 0.8, a new seed each time, at most 256 tokens an
answer (it says when an answer was cut there). Without a prompt it is a conversation: every message
is sent with the earlier ones, whose part of the prompt comes from the prefix cache. When the
conversation no longer fits the model's context, it says so and leaves the message out; `/clear`
starts a new one, and an empty line or `/bye` quits. `--raw` gives the model the text as it is, each
line alone, and decodes greedily: for a base model, or a benchmark that needs an exact prompt.

`--metrics-json` (`bfi run` with a prompt, `bfi bench`) prints one JSON object of the
`own_model.serve` stage metrics on stdout: `engine` and `host` (both `"bfi"`), `loadMs`,
`firstTokenMs`, `decodeTokensPerSec`, `residentBytes` (weights plus the prefix cache),
`cacheHit` (a prefix-cache hit), `promptTokens`, `completionTokens`, and the
[device figures](#cpu-or-gpu) `device`, `gpuBusyMs` and `gpuPeakBytes`. `bfi run` sends the
completion to stderr, and its `promptTokens` include the chat template's unless `--raw` is given;
`bfi bench` reports its cold tg run (prefix cache emptied first) and adds
`ppTokensPerSec` and `tgTokensPerSec` (equal to `decodeTokensPerSec`: one clock, one rate —
the forwards in the window from the first token chosen to the last token's forward),
`ppPromptTokens` (the prompt tokens the pp run read), `prefillGroups` (the CPU kernels a long
prompt runs on: `amx-int8`, `avx512-vnni`, `i8mm` or `none`) and `peakMemoryBytes` (the most memory
the process held, on Windows and Linux; `null` on macOS). For a model whose
[experts are read from disk](#models-larger-than-memory) it also adds `expertHitRate`,
`expertBytesReadPerToken`, `expertBytesPerToken`, `expertBudgetBytes`, `expertPeakBytes` and `expertReaders`,
and for the decode window alone `expertDecodeBytesReadPerToken`, `expertDecodeWaitedMsPerToken`,
`expertDecodeComputedMsPerToken` (the rest of the time), `expertDecodeReads`, and per read
`expertDecodeQueuedMsPerRead`, `expertDecodeReadMsPerRead` and `expertDecodePlacedMsPerRead`.

### Tenant models and LoRA adapters

BuilderForce owns the model registry; `bfi` reads the manifests it writes. A tenant artifact
lives in the store (`~/.builderforce/models`, or `BFI_MODELS_DIR`) under
`tenant/<artifactId>/` with a `manifest.json` (the `ArtifactManifest` contract: id, tenantId,
format, architecture, base, adapterOf, files, license, provenance, metrics).

- A `gguf` artifact is served as `tenant/<artifactId>`.
- A `lora-adapter` artifact (`adapter_config.json` + `adapter_model.safetensors`) is served as
  `tenant/<artifactId>` when its base is in the store: the `adapterOf` / `base.artifactId`
  tenant GGUF, or a pulled GGUF of its `base.hfRepo` (or that repo's `-GGUF` twin). Loading it
  loads the base and merges the adapter.
- Any other format, a bad manifest, or an adapter without its base is not served; `bfi ls`
  reports each one and why on stderr.

`bfi ls` prints each tenant model's format, base, license and eval scores. `GET /v1/models`
lists tenant models with `"owned_by": "tenant"` and a `provenance` object (artifactId,
tenantId, format, architecture, base, adapterOf, license, provenance, metrics); other models
are `"owned_by": "bfi"`. `/api/tags` puts the same block in `details`.

`--adapter <dir>` merges a PEFT LoRA adapter at load:
`W += (alpha/r)·B·A` (`alpha/sqrt(r)` with rsLoRA) on the attention and MLP projections. The
base may be `qwen3`, `qwen35`, `llama`, `gemma3` or `phi3`, each checked with a published adapter
against the same one merged before conversion (`phi3` on its first 4 layers; Bonsai 2's folded
weights, on the 4B's first 4 layers, against llama.cpp applying the adapter); any other
architecture is refused by name.
Each merged tensor is dequantized and kept as f32, so it costs 4 bytes per weight instead of
its quantized size (a Q8_0 tensor grows about 3.8×, a Q4_K one about 7×); untouched tensors
stay quantized, and an all-zero adapter leaves the weights bit-identical. DoRA, `fan_in_fan_out`,
bias training, rank or alpha patterns, `modules_to_save` and `lm_head` / embedding targets are
refused with a typed error, as are an architecture mismatch, a missing target tensor and a
rank or shape mismatch. A qwen35 `q_proj` (the query and its gate) is merged like any other. An
architecture refusal reads `adapter_architecture_mismatch: …` and a store adapter whose
base is not installed `adapter_base_missing: <base>` — the codes the BuilderForce hosts use;
`bfi serve` answers a refused adapter with 422 `adapter_refused: …`. `@seanhogg/bfi-node` and `@seanhogg/bfi-web` take the same adapter as
the `loraAdapter` load option (beside `draftModel`). On WebGPU each target is merged on
the CPU and uploaded as an F16 matrix (2 bytes per weight); a merged target bigger than the
device's largest buffer is refused with `adapter_refused:`. The WebGPU adapter path is not
yet validated on a GPU device (its tests check the merged bytes handed to the upload).

### Point your tools at it

| Client style | Base URL |
|---|---|
| OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) | `http://127.0.0.1:<port>/v1` |
| Anthropic (`/v1/messages`) | `http://127.0.0.1:<port>/v1` |
| Ollama (`/api/chat`, `/api/generate`, `/api/tags`, ...) | `http://127.0.0.1:<port>` |

If the model's chat template refuses the conversation, bfi tries once more with adjacent
turns combined and system and tool text labelled. A successful retry adds
`"prompt_folded": true` beside usage in the answer or the stream frame carrying token counts. A second refusal
returns HTTP 400 with `prompt_refused` and the original reason. See the
[CLI release notes](docs/cli-release.md) for client compatibility.

Every generating response reports its serve timings, from the same clock as
`bfi run --metrics-json`:

- `/v1/chat/completions`, `/v1/completions` and `/v1/messages` add a `timings` object beside
  `usage`: `loadMs` (the load this request waited for; 0 when the model was already resident),
  `firstTokenMs`, `decodeTokensPerSec`, `promptTokens`, `completionTokens`, `cacheHit` (part
  of the prompt came from the prefix cache), `device`, `gpuBusyMs` and `gpuPeakBytes`
  ([null when not measured](#cpu-or-gpu)). A stream carries it on its final frame: the last
  OpenAI chunk (the one with `finish_reason`), or the Anthropic `message_delta`.
- `/api/chat` and `/api/generate` fill Ollama's own fields, in nanoseconds: `load_duration`,
  `prompt_eval_duration` (to the first token), `eval_duration` (first token to the end) and
  `total_duration`, beside `prompt_eval_count` / `eval_count`.

`bfi serve` listens on loopback only. With `--auth`, every route but `/health` needs a key, sent as
`Authorization: Bearer <key>` or `x-api-key: <key>`: set `BFI_API_KEY` to choose it, or `bfi serve --auth`
prints a generated one (it is also the `token` in `bfi.json`).

`POST /api/pull` and `DELETE /api/delete` change the store, so by default they answer 403. They work when the
server starts with `--allow-model-writes` (or `BFI_ALLOW_MODEL_WRITES=1`) AND `--auth`, loopback only — the
server refuses to bind otherwise. A pull resolves the repo's GGUF on the Hub (or `HF_ENDPOINT`), refuses files
whose size the Hub did not report, anything over a 256 GiB total cap and anything the disk has no room for,
and downloads with the CLI's resumable, sha256-checking code (`crates/bfi-store`), atomically published. Streaming
pulls answer NDJSON (`pulling manifest`, then `downloading` lines with real `total`/`completed` as the bytes
arrive, then `success`, or one `error` line); the success payload carries `verified: true|false` — false when the
Hub offered no digest to check the bytes against, so unverified bytes are never called verified. A failure after the
stream began is its `error` line (status 200); with `"stream": false` it is a status: 404 no such file or quant (or
repo, when the Hub says so), 409 another pull of the file, 502 the Hub, which also covers a repo it denies (its answer
for one that does not exist), 507 no room.

Chat, show and delete take the name a model was pulled by (`org/name:quant`, or its alias) as well as the one
`bfi ls` lists. One pull or delete runs at a time (a second is 409). A delete unloads the model first when it is
loaded and idle; it is 409 while the engine is loading or generating, or when the model is a tenant base with
adapters over it (delete those first), and 404 when the model is not installed. A client that leaves stops its
pull: the download never finishes detached, what it fetched stays as a resumable partial, and the next pull goes on
from it. A Hub connection that sends nothing for 60 seconds ends the pull (`BFI_HF_TIMEOUT_MS`, in milliseconds,
tunes it); there is no limit on the whole download, so a big model on a slow link is not cut.

## Layout

| Path | What |
|---|---|
| `crates/bfi-gguf` | GGUF v2/v3 reader and GGML type registry (including PrismML `PQ2_0` / `PTQ1_0`) |
| `crates/bfi-core` | Tensor and Backend trait; CPU kernels, and the optional WebGPU backend |
| `crates/bfi-models` | Architecture registry (`mamba`, `qwen3`, `qwen35`, `llama`, `gemma3`, `phi3`, `qwen3moe`, `glm4moe`, `deepseek2`); PEFT LoRA adapters merged at load |
| `crates/bfi-runtime` | Tokenizer, sampler, `mix_decode` concurrent token mixing and `generate_batch`, prefix cache, grammar-constrained decode (a GBNF subset: token-id unions, single literals and a JSON-object prefix; `json_schema` and grammars outside the subset are refused up front, never decoded unenforced), embeddings, model store with tenant manifests, `own_model.serve` metrics, `bfi fit` |
| `crates/bfi-prefix` | The shared, byte-bounded prefix cache |
| `crates/bfi-engine` | Load and chat engine shared by the Node and browser packages |
| `crates/bfi-node` | The Node addon, `@seanhogg/bfi-node` |
| `crates/bfi-web` | The browser build, `@seanhogg/bfi-web` |
| `crates/bfi-server` | OpenAI / Anthropic / Ollama HTTP API |
| `crates/bfi-store` | Model store operations shared by the CLI and server: Hugging Face resolve and resumable hashed download, store listing and removal |
| `crates/bfi` | CLI: `pull`, `run`, `serve`, `ps`, `fit`, `ls`, `rm`, `bench`, `bench-agent`, `bench-kernel`, `tune`, `import-ollama` |
| `crates/bf-context` | Loopback context service used by BuilderForce Desktop and the Builderforce extension |
| `crates/bf-teach` | `bf-teach-helper`: records a program's UI actions and replays them, over JSON lines on stdin/stdout (Windows and macOS) |
| `crates/bf-home` | The per-user `~/.builderforce` directory (paths with env overrides, user-only discovery-file writes) shared by bf-context, bfi-server and the model store |
| `crates/bf-index` | Code index (tree-sitter, BM25, local embeddings, reference-ranked repo map) |
| `crates/bf-compress` | LLMLingua-2 token-level prompt compression; code fences, paths and numbers are never touched (ONNX model behind the `compress` feature) |

## Build

```sh
cargo build --workspace
```

The default build has no ONNX Runtime and downloads no model. LLMLingua-2 compression is opt-in:

```sh
cargo build -p bf-context --features compress
```

### Measure a CPU thread count for a model

Run `bfi tune <model>` once on a quiet machine with a plain local GGUF. The command
runs three rounds with fresh processes at the normal physical-core count, half
that count rounded up, and one thread, skipping duplicate counts. Each trial
requests 128 prompt tokens and 64 generated tokens. A count qualifies only if
its lowest decode rate exceeds the default's highest and its median improves
by more than 5%. Median prompt throughput, time to first token and resident
model plus cache bytes must each stay within 5% of baseline or improve. Resident
bytes exclude process overhead. Generated text must match across the trials.

Later plain `bfi run` calls automatically reuse qualifying measurements from
`cpu-tuning` under the BuilderForce home directory. Changing the executable or
model file metadata, CPU identity, available core count or kernel settings
invalidates the result. Explicit `BFI_THREADS` and `RAYON_NUM_THREADS` settings
take precedence. Run calibration again after changing power settings. The release
binaries tune as they are, unless `BFI_BACKEND` names a GPU or is `fastest`. A build from source
with the `cuda`, `rocm`, `metal` or `vulkan` feature requires `BFI_BACKEND=cpu`
for tuning and reuse. The server,
desktop addon and benchmark commands keep their own thread selection.

### CPU or GPU

`BFI_BACKEND` names the device `bfi run`, `bfi serve` and the benchmark commands use:

| `BFI_BACKEND` | Device |
|---|---|
| unset, `auto` | The CPU in the release binaries. A GPU is never chosen for you there. |
| `cpu` | The CPU |
| `fastest` | The CPU or the GPU, whichever a short measurement finds faster for the model |
| `gpu`, `wgpu` | This machine's GPU: through Metal on macOS, Vulkan elsewhere |
| `vulkan` | The GPU through Vulkan (Windows, Linux) |
| `metal`, `mps` | The GPU through Metal (macOS) |
| `cuda`, `nvidia` / `rocm`, `hip`, `amd` | Only in a build from source with the `cuda` / `rocm` feature |

A name that is unknown, or whose device is not there, is an error that lists what is available:
`bfi serve` stops at start, and never runs on the CPU instead.

In the release binaries the GPU runs `qwen3` models whose weight matrices are `Q1_0`, `Q8_0`, `F16`,
`F32`, `Q4_K` or `Q6_K`. It is opt-in because it is not always the faster device: on a
[Ryzen 7 with integrated Radeon graphics](docs/bench/ryzen-2026-12-28.md) bfi was slower on the GPU than on the CPU.
A laptop's [GeForce RTX 4050](docs/bench/rtx-4050-windows-2026-12-31.md) has been measured too.

With `BFI_BACKEND=fastest`, bfi times a short prompt and a few generated tokens on the CPU and then
on the GPU the first time it loads a model. It uses the GPU when a typical request (1,024 prompt
tokens and 256 generated ones) would run at least 1.15 times as fast there. The first load takes
longer; later loads read the speeds from
`~/.builderforce/device-choice.json` (`BFI_DEVICE_CACHE` names another file). They are measured again
after an update of bfi or the GPU driver, and not kept when other programs used more than a quarter of
the CPU. The model runs on the CPU, and `bfi` says why, when:

- there is no GPU, or only a software one, or the build has no GPU engine;
- the GPU cannot run the model: another architecture or weight format, an embedding model, speculative
  decoding, or too little memory;
- the GPU ran out of memory while the model loaded, or was lost. It is then not tried again for that model
  for 24 hours;
- the last two attempts to use the GPU for that model ended bfi. It is then not tried again until the driver
  or bfi is updated, or you pass `--reprobe`.

When a GPU that `fastest` chose is lost while `bfi serve` answers, the running request fails and the next
one loads the model on the CPU. A GPU you asked for by name is not replaced: every later request
returns an error that says it is lost, until you restart `bfi serve`.

`--reprobe` forgets what is known about a model and measures it again; `bfi serve` does so once per
model. Use it for one start. Do not leave it in a service's command: every restart would then forget that
the GPU ended bfi before, and a driver that crashes would do so again and again.

`bfi` says at each load which device it uses and why, and names each feature you asked for that is off
there. The server reports the same:

- `/api/ps` (each model): `device`, `adapter` (the GPU's name), `deviceReason`, `features` (a list of
  `{name, on, reason}`) and `vramBytes`, the most GPU memory the model's last run held. `bfi ps` shows
  them as DEVICE, VRAM and WHY.
- `/health`, which needs no key: `device` only.
- `timings` on a response, and `--metrics-json`: `device`, `gpuBusyMs` (how long the GPU worked on this
  run) and `gpuPeakBytes` (the most GPU memory it held).

A figure that was not measured is `null`, never 0.

### Models larger than memory

A mixture-of-experts model uses only a few of its experts for each token. On the CPU, bfi can leave the
experts in the file and read them when a token needs them, keeping the ones used most in memory. The
answer is the same; it takes longer, and by how much depends on the drive and the memory.

On a Ryzen 7 7735HS with 62.8 GiB of memory and an NVMe drive, GLM 4.5 Air Q4_K_M (73 GB) gives 0.9 to 1.2 tokens
per second by `auto`, and 0.5 to 0.7 with `BFI_EXPERT_MEMORY=14GiB` and `BFI_KV_TYPE=q8_0`. The first token of a short prompt takes about
25 seconds after a load. That is enough to try such a model, or for work that can wait, and too slow for a chat.
[The measurements](docs/design/moe.md#what-to-expect) say how they were made.

`BFI_EXPERT_MEMORY` decides, for every command that loads a model:

| `BFI_EXPERT_MEMORY` | Experts |
|---|---|
| unset, `auto` | In memory when the whole model fits, else on disk with the memory that is left. |
| `all` | All in memory, without checking that they fit |
| a size, such as `24GiB` or `24GB` | On disk, through this much memory |

`auto` gives a model what is available now less 2 GiB, or less half of it where that is less. On a PC with
64 GiB, 58 of them available, a model of 50 GiB is all in memory. It counts the weights, a draft model, a
conversation of 4,096 tokens and a prefix cache of the size you gave (`--prefix-cache-mb`), if you gave one.
A conversation that grows longer takes memory from the experts on disk, down to what one token's experts
need; after that the machine has to find it. Other programs get memory from the experts too: while the model is loaded, also between two
answers, bfi looks once a second at what is available, gives back what they need to keep the 2 GiB free, and
takes it again when they are done. A size you set does not change. Only where the system does not say what is available, `auto`
goes by the machine's memory: half of 75% of it. Everything but the experts is always in memory.

A model is refused only when it does not fit with its experts on disk, before any conversation. The error says
what it needs, and `bfi serve` answers it as a 503 that starts with `cpu_memory_exceeded:`. A size too small
for one token's experts is such an error too. In a Linux container, the container's limit counts. On macOS the
system's figure includes memory that other programs are using, so `auto` may keep too much in memory there:
give a size if the machine starts to swap.

When a request to `bfi serve` names another model, the one in memory is dropped first if the new one has
experts and would not fit whole beside it. A new one without experts takes the place of a model that reads its
experts from disk in the same way. If the new one does not load, the next request that names no model gets the
old one back. A model with experts that could not load on this machine even alone is refused, and the one in
memory stays.

A model file must not change while it is loaded with experts on disk: a request then fails and names the file.

- `bfi` says at each load where the experts are, the memory for them and how much of them one token uses.
- `bfi fit` says when a model fits only with its experts on disk, and the most it then reads per
  token. It compares with 75% of the machine's memory, not with what is available now, and says so. So a load
  may keep in memory what `bfi fit` counts as read from disk, or the reverse. In `--json` the experts are
  `experts: {budgetBytes, bytesPerToken}`, with `fits` true and `needBytes` still that of the whole model.
- `/api/ps` has `experts` for such a model: `memory` (`resident` or `paged`), `fileBytes`, `bytesPerToken`
  and, when paged, `budgetBytes`, `heldBytes`, `hitRate`, `bytesRead` and `times`. `bfi ps` shows them on a
  line under the model.
- `times` are totals since the load, in nanoseconds: `waitedNs` that requests waited for experts, and, summed
  over the `readers`, `queuedNs` before a reader took a job, `readNs` in the file and `placedNs` converting and
  storing. `jobs` is how many there were, one for each of an expert's three matrices.
- `bfi bench` prints the hit rate, the bytes read per token, the peak memory, and of a decoded token the bytes
  read, the time waited for experts and the time left for computing.

### `bfi` engine options

`bfi run`, `bfi serve`, `bfi bench` and `bfi bench-agent` take the same engine flags. `bfi serve` also reads them from the environment, so a supervisor or service manager can set them:

| Flag | Env (`bfi serve`) | What |
|---|---|---|
| `--spec-lookup` | `BFI_SPEC_LOOKUP=1\|true\|on` (`0\|false\|off` turns it off) | Prompt-lookup speculative decoding: draft tokens from n-gram matches in the context and verify them in one forward pass. Off by default. `bfi bench --spec-lookup` also times it against plain decode and reports the acceptance rate; `--metrics-json` reports plain decode only and refuses it and `--draft-model`. |
| `--draft-len N` | | Tokens drafted per verify pass with `--spec-lookup` (default 4). |
| `--prefix-cache-mb N` | `BFI_PREFIX_CACHE_MB=N` | Prefix-cache budget in MiB: the cached K/V of earlier prompts, reused when a request shares their prefix (default 1024). |
| `--draft-model <gguf>` | | Draft-model speculative decoding with a smaller GGUF that shares the target's vocabulary; exclusive with `--spec-lookup`. |
| `--adapter <dir>` | | A PEFT LoRA adapter merged into the model at load ([tenant models and LoRA adapters](#tenant-models-and-lora-adapters)). A tenant `lora-adapter` model brings its own adapter; an explicit `--adapter` wins over it. `bfi serve` refuses the flag: it has no default model, and a model a request names loads with its own adapter only. |
| `--reprobe` | | Measure the CPU and the GPU for the model again ([CPU or GPU](#cpu-or-gpu)). For one start, not for a service's command. Refused unless `BFI_BACKEND=fastest`. |

The CPU kernels are chosen from what the CPU has. These variables override a choice, for a measurement or a bug report; each is read once per process, and an unknown value is reported on stderr and ignored:

| Env | What |
|---|---|
| `BFI_WEIGHT_LAYOUT` | `gguf` keeps the original rows. The default `auto` stores `Q4_K`, `Q6_K` and `Q8_0` matrices in interleaved groups of 16 rows on arm64 with `i8mm` and x86_64 with AVX-512 VNNI and either 256-bit data paths or visible Intel AMX. Other Intel CPUs with AVX-512 VNNI and AMD CPUs with AVX2 but no AVX-512 store just `Q4_K` and `Q6_K` in groups. `groups` selects every available layout. Only a partial last group takes extra space for padding. Experts read from disk are always kept in rows. |
| `BFI_AMX` | Set to `0` to disable AMX tile use during prompt processing. On Linux with AVX-512 VNNI, AMX int8 and permission to use the tiles, the engine uses them for calls of at least 128 tokens. The weight layout decision is independent of this setting. |
| `BFI_DECODE_STEP` | One decode step for every weight that lists it (`tile`, `tile+prefetch`, `rows`, `rows+prefetch`, `stream+prefetch`; for interleaved weights `groups`, `groups+prefetch`) instead of the one timed fastest (`auto`). |

### `bf-context` commands

Use **BuilderForce Workspace** in the Builderforce extension for MCP. Migrate legacy `synapse mcp` and `bf-context mcp` registrations to that server. The extension can use the loopback context service for hybrid search and compression when available.

```sh
bf-context serve                         # run the loopback service the Builderforce extension discovers
bf-context index <dir>                   # index a workspace once and print its status
bf-context remove <dir>                  # stop indexing a workspace and delete its index
bf-context search <dir> <query>          # search a workspace and print the hits as JSON
bf-context repo-map --root <dir> [--max-tokens N] [--focus <path>…] [--query <task>…]
                                         # print the reference-ranked repo map
bf-context compress [--rate R] < file    # LLMLingua-2 compress stdin to stdout (`compress` feature)
```

`repo-map` ranks files by how much the rest of the code depends on them (PageRank over the reference graph) and lists each file's most-referenced definitions with their signature lines, within the token budget (default 1500, max 8000). `--focus` paths and the files, file names and symbols named in `--query` personalize the ranking: they rank first and their neighbourhood next. The same options are on `POST /v1/repo-map` (`maxTokens`, `focus`, `query`).

Each workspace has one index file, which several builds can use at once: each embedding recipe keeps its own vectors, and vectors that no build has used for 14 days are deleted. The space they leave is given back a little at a time. An index file made by a release up to 2026.12.23 has to be rewritten once before it can shrink, and nobody can write to it meanwhile, so this is only done up to 128 MB. A larger one stays as large as it is and reuses its free space for the next vectors. `bf-context remove <dir>` (`POST /v1/remove`), while no other build has the workspace open, gives that space back; when the workspace is added again, it is indexed and embedded from the start. A removal fails with an error while the service still uses the index, and can be repeated; otherwise the service deletes the file later, also after a restart. That another process has the file open is noticed on Windows only. The workspace of a folder that is gone is removed by its exact path, letter case included; the command says so when it finds no index there.

`compress` keeps the share `R` of prose tokens (default 0.5) that the LLMLingua-2 classifier marks as load-bearing, in their original order; fenced code, paths, URLs, inline code and numbers are copied verbatim. Token counts go to stderr, so the output pipes cleanly. The same operation is `POST /v1/compress`, available with `--features compress`.

The code index parses Rust, TypeScript, JavaScript, Python, Go, Java, C# (`.cs`), Ruby (`.rb`), PHP (`.php`), Kotlin (`.kt`, `.kts`) and Swift (`.swift`) with tree-sitter.

### Golden dequant (PRD §8 M2)

CI `cargo test -p bfi-gguf` does **not** need weights. To sample 8 real blocks of each M2 type (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `PQ2_0`, `PTQ1_0`) from a Bonsai / qwen3 GGUF:

```sh
BFI_GOLDEN_GGUF=/path/to/model.gguf cargo test -p bfi-gguf --test golden_dequant -- --ignored --nocapture
```

To compare against llama.cpp C-reference dumps (`<TYPE>-<i>.f32`, little-endian f32, one block each), set `BFI_GOLDEN_REF=/path/to/dumps`. Bit-exact by default; `BFI_GOLDEN_ULP=1` allows ≤1 ULP.

Tokenizer (2,000-line mixed corpus) and greedy 20-prompt identity vs llama.cpp:

```sh
BFI_GOLDEN_GGUF=/path/to/qwen3.gguf cargo test -p bfi-runtime --test golden_tokenize -- --ignored --nocapture
BFI_GOLDEN_GGUF=/path/to/qwen3-0.6b.gguf cargo test -p bfi-runtime --test golden_greedy -- --ignored --nocapture
```

Optional: `BFI_LLAMA_TOKENIZE` (llama-tokenize binary), `BFI_LLAMA_IDS` / `BFI_LLAMA_LOGITS` dump dirs.

History was extracted from `SeanHogg/Builderforce.ai` (`desktop/`).

## npm releases

Bump the versions in Cargo.toml, both npm manifests and the CLI release notes together.
Every push to main checks each package on npm and its matching Git tag. A missing version
or tag triggers that package’s build and tests. CI checks npm again before publishing with
provenance. Tag recovery uses npm’s gitHead.

`release.yml` publishes both packages, and only from main. In npm, set `release.yml` as the
workflow of each package’s Trusted Publisher. Without one, a new publication needs NPM_TOKEN.

Dispatch `release.yml` on main to build both and publish what is missing. Dispatch
`bfi-node.yml` or `bfi-web.yml` to build one package without publishing it. Pushes to
`bench/bfi-web-*` also build the web artifacts for testing. `cli-release.yml` releases the CLI.

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](./LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](./NOTICE.md) has the wording to paste, and says where work by others is credited.

Parts are ported from ggml, llama.cpp and ik_llama.cpp: any copy must also keep
the notices in [THIRD_PARTY_NOTICES](./THIRD_PARTY_NOTICES), which cover the Rust crates in the shipped binaries too.
