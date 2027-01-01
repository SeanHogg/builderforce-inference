# @seanhogg/bfi-web

Run GGUF models in the browser, with no server.

```sh
npm install @seanhogg/bfi-web
```

- **WebGPU:** runs `qwen3` files in selected formats, such as PrismML's 1-bit **Bonsai** (GGUF `Q1_0`).
- **CPU** (wasm SIMD128): runs the `mamba`, `qwen3`, `qwen35`, `llama`, `gemma3`, `phi3`, `qwen3moe` and `glm4moe` families, and is the
  fallback when there is no GPU. No published `glm4moe` model fits in a browser's 4 GiB.
- `support().backends.*.architectures` and `weightTypes` list what each backend accepts.

It uses the same crates as the native `bfi` binary (`bfi-gguf`, `bfi-core`, `bfi-models`,
`bfi-runtime`), exposed as the `BfiEngine` class from Builderforce spec 34 §3.1. The same `.wasm`
runs in a Node `worker_threads` worker (CPU only).

## Performance

Bonsai 1.7B (1-bit, 248 MB) on the browser **CPU**, headless Chromium 156 on Windows, 2026-12-17,
median of 3. [Recorded results](https://github.com/SeanHogg/builderforce-webcontainers/blob/main/DONE.md)

| Metric | Result |
|---|---:|
| Warm load | 9.6 s |
| Prompt reading | 2.81 tokens/s |
| Time to first token | 498 s |
| Decode | 1.79 tokens/s |

The CPU path is a fallback for short prompts, not interactive agent use. WebGPU speed has not been
measured: the test machine exposed no WebGPU adapter.

## Build

```sh
# once: rustup target add wasm32-unknown-unknown && cargo install wasm-pack
wasm-pack build crates/bfi-web --target web --release --out-dir pkg
```

Output lands in `crates/bfi-web/pkg/` (`bfi_web.js`, `bfi_web_bg.wasm`,
`bfi_web.d.ts`). The workspace `.cargo/config.toml` builds wasm32 with
`+simd128` (a `RUSTFLAGS` env var replaces it — keep the flag there). Type-check only:

```sh
cargo check -p bfi-web --target wasm32-unknown-unknown
```

Natively the crate is empty on purpose: all its dependencies are wasm32-only,
so `cargo build --workspace` never turns on `bfi-core/webgpu` for the native
`bfi` binary.

The engine itself — the state machine, load, chat and `contextFor` — is
`crates/bfi-engine`, shared with `crates/bfi-node` (the same `BfiEngine` class
as a native Node addon); this crate is its wasm-bindgen face.

## API

```ts
import init, { BfiEngine } from "@seanhogg/bfi-web";
await init();

const s = await BfiEngine.support();        // adapter probe, no device
// Top level = the WebGPU adapter (contract v2, unchanged). Per backend:
// s.backends.webgpu = { supported, reason?, maxBufferBytes, maxStorageBufferBindingSizeBytes, f16, architectures, weightTypes }
// s.backends.cpu    = { supported: true, simd, threads, kvBudgetBytes, maxMemoryBytes, deviceMemoryBytes?, architectures, weightTypes }
// architectures = the GGUF general.architecture values that backend's load accepts (more on the CPU):
// refuse any other file before downloading it. weightTypes = the same for its matrices' GGML types ("Q4_K", …).
// s.embedding       = { revision, pooling, normalised }: embed()'s recipe, known before any model is loaded.
// s.embeddingModels = the same for each model with a recipe of its own, by name: { "qwen3-embedding-0.6b": … }.
// It names the recipe; it does not say embed() is available: only a qwen3 model on the CPU embeds.

const engine = await BfiEngine.create();    // { backend?: "webgpu" | "cpu" | "auto" }; auto = WebGPU if an
                                            // adapter exists, else CPU. "webgpu" rejects "webgpu_unavailable: …"
engine.backend;                             // "webgpu" | "cpu": the loaded model's, else the opened one
const res = await fetch(".../Bonsai-1.7B-Q1_0.gguf");
// Predict the served context before downloading (same math as load):
const ctx = BfiEngine.contextFor({ layers: 28, kvHeads: 8, headDim: 128,
  trainedContext: 32768, f16: s.f16 });          // 18688 with f16, 9216 without
const cpuCtx = BfiEngine.contextFor({ layers: 28, kvHeads: 8, headDim: 128,
  trainedContext: 32768, backend: "cpu" });      // 2304 (f32 KV, 512 MiB budget)
// A qwen35 file (Qwen3.5, Bonsai 2) also needs recurrentLayers and recurrentLayerBytes: BfiContextShape.

const info = await engine.load(res.body!, Number(res.headers.get("content-length")),
  (loaded, total) => console.log(loaded / total),
  { kvBudgetBytes: 2 * 2 ** 30 });               // optional; 2 GiB WebGPU / 512 MiB CPU default
// info = { arch: "qwen3", backend, contextTokens, vocab, params, kvF16, fallback? }
// fallback = { code, detail }: why an "auto" engine loaded this file on the CPU (codes below).
// The CPU's memory limit applies ("cpu_memory_exceeded: …"). With a GPU, its device stays open,
// holding no model, and the engine's next file may use it. "webgpu" never falls back.

const ac = new AbortController();
const final = await engine.chat(JSON.stringify({
  messages: [{ role: "user", content: "Hi" }],
  stream: true, max_tokens: 256, temperature: 0.7,
}), (chunkJson) => console.log(JSON.parse(chunkJson)), ac.signal);
// final = chat.completion JSON with usage + finish_reason + reusedPrefixTokens (prompt tokens
// served from the prefix cache; load option prefixCacheBudgetBytes sizes it, 0 disables; kvDtype: "f16"|"f32"|"q8_0")

engine.unload();
```

### CPU backend

The CPU backend runs the native `bfi`'s own `CpuBackend` kernels (`Q1_0`
matmuls on the packed weights, no dequantized copy) through `bfi-models`'
`StreamLoader` → `Session`; the chat loop is shared with WebGPU. It
computes on the calling thread and yields a macrotask (`setTimeout(0)`) after
every decode step and every 4 prompt tokens, so an `AbortSignal` lands
promptly — host it in a Worker to keep a page responsive.

- **SIMD**: the `Q1_0` row dot, the f32 dot and attention's `axpy` have wasm
  SIMD128 paths (`bfi-core/src/simd/wasm.rs`), proven bit-identical to lane-order
  scalar twins and within float rounding of the sequential reference
  (`wasm-pack test --node crates/bfi-core`).
- **Threads**: the default artifact is single-threaded (`threads: 1`). A
  SECOND, optional artifact runs the CPU kernels on rayon over
  wasm-bindgen-rayon's Web Worker pool:

  ```sh
  node crates/bfi-web/build-threads.mjs       # → crates/bfi-web/pkg-threads/
  node crates/bfi-web/thread-check/run.mjs    # headless-Chrome proof (COOP/COEP)
  ```

  It is built on the PINNED `nightly-2026-10-15` (`build-threads.mjs`: atomics +
  bulk-memory + mutable-globals + SIMD128, `-Z build-std=panic_abort,std`,
  `--no-default-features --features threads`); native builds and the default
  artifact stay on stable — there is no repo-wide `rust-toolchain.toml`. It is
  CPU-only (wgpu's wasm types are not `Send` with atomics), needs a
  cross-origin-isolated page (`SharedArrayBuffer`), and is served as plain files
  (`wasm-bindgen-rayon`'s `no-bundler` mode: the pool's helpers load the glue by
  URL). Call `initThreads(n)` (inside a worker) before `BfiEngine.create`; then
  `support().backends.cpu.threads` reports `n`. `threadCheck(rows)` is the
  shipped self-check: a Q1_0 matmul on the pool bit-compared with one thread.
  Not in Node: the pool spawns Web Workers, which Node's `worker_threads` does
  not provide as a `Worker` global.
- **Memory**: weights stay packed in wasm memory; the KV cache is f32,
  budgeted at `kvBudgetBytes` (default 512 MiB → Bonsai 1.7B 2 304 tokens,
  4B / 8B 1 792). wasm32 stops at 4 GiB: when weights + KV + a 256 MiB working
  set exceed it, `load` rejects `cpu_memory_exceeded:` from the header alone,
  before any weight is placed.

### `chat` request mapping

| OpenAI field | bfi |
|---|---|
| `messages` (string or content parts; `tool_calls`, `tool_call_id`, `name`) | rendered with the GGUF `tokenizer.chat_template` (minijinja + Python-method shims), ChatML fallback |
| `tools`, `tool_choice` | template `tools`; `required` / named choice → JSON-constrained decode; output parsed into `tool_calls` (`<tool_call>` around JSON or around GLM's keys and values, or JSON alone) |
| `max_tokens` / `max_completion_tokens` | capped by the loaded context; omitted = until context end |
| `temperature` (default 0.8), `top_p`, `top_k`, `min_p`, `presence_penalty`, `seed` | `bfi_runtime::SampleParams` |
| `stop` (string or array) | held back while partially matched, cut on match |
| `stream` | `true` → `onChunk` receives `chat.completion.chunk` JSON; `false` → only the resolved completion |
| `stream_options.include_usage` | final usage-only chunk |
| `response_format: json_object` | JSON-object-constrained decode. `json_schema` is refused as unsupported: the schema is never enforced |

The KV cache keeps the previous turn's tokens: a follow-up request that repeats
the conversation so far only prefills the new suffix.

### `load` options

| Option | Default | Meaning |
|---|---|---|
| `kvBudgetBytes` | 2 GiB WebGPU / 512 MiB CPU | total KV-cache budget; sets the served context |
| `kvDtype` | CPU: `BFI_KV_TYPE` (native) or f32; GPU: the adapter's choice | `"f16"` \| `"f32"` \| `"q8_0"` KV element type. On the CPU the cache's type (`f16` halves it; `q8_0`, CPU only, stores 34 bytes per 32 values), so the same budget serves more context; a head dim that is not whole blocks stays f32. On the GPU `f16` / `f32` override the adapter's choice (`f16` without `shader-f16` falls back to `f32`, no error) and `q8_0` keeps it |
| `prefixCacheBudgetBytes` | 1 GiB native / 256 MiB wasm (clamped to 1 GiB there) | host memory of the prefix cache (K/V rows + logits of earlier prompts). `0` disables reuse |
| `kvPageTokens` | `0` | tokens per KV page of the prefix cache. `0` keeps whole snapshots; above 0 a KV-only model's cached sequences are fixed-size pages shared between conversations (stored once, evicted per page). Recurrent-state models stay whole snapshots |
| `draftModel` | none | `{ chunks, totalBytes }`: a second GGUF for speculative decoding (below) |
| `loraAdapter` | none | `{ chunks, totalBytes, config, architecture? }`: a PEFT LoRA adapter merged into the model at load (below) |
| `modelPath`, `expertMemory` | none | `bfi-node` only (its README): weights read from the model's file. Refused here with `load_failed:`, a browser has no files to read. `BfiEngine.expertSizes(path)` is `bfi-node` only too |

### LoRA adapters: `loraAdapter`

```ts
const info = await engine.load(baseRes.body!, baseBytes, onProgress, {
  loraAdapter: {
    chunks: adapterRes.body!,          // adapter_model.safetensors
    totalBytes: adapterBytes,
    config: adapterConfigJson,         // the parsed adapter_config.json
    architecture: "qwen3",             // optional: refuse a base of another architecture
  },
});
// info.loraAdapter = { targets, rank, scale }
```

- The adapter's bytes are read **first**, before the base GGUF; progress restarts at 0 for the base.
- Every family the CPU runs takes one, except `mamba`, `qwen3moe` and `glm4moe`. Each target (`q/k/v/o_proj`, `gate/up/down_proj`; phi3's
  `qkv_proj` and `gate_up_proj`; qwen35's `linear_attn.*`) gets `W += scale·B·A`
  with `scale = alpha/r` (`alpha/sqrt(r)` with rsLoRA). A merged tensor is held as f32
  (4 bytes per weight), counted toward the CPU memory limit.
- WebGPU: each target is merged on the CPU (the same merge) and uploaded as an F16
  matrix (2 bytes per weight); every other tensor stays packed. A merged target bigger
  than the device's largest buffer (`maxBufferSize`) is refused with `adapter_refused:`
  before any weight is uploaded. **This path is not yet validated on a GPU device**: its
  tests compare the merged bytes handed to the upload with the CPU loader's, without a device.

### Embeddings: `embed`

`engine.embed(JSON.stringify({ input: "text" | ["text", …] }), signal?)` resolves with the
OpenAI `embeddings` list (`BfiEmbeddingsResult`). The vector is the model's own hidden
state: the input's tokens plus the model's end token, the LAST token's state after the
output norm, L2-normalised (`n_embd` floats; Bonsai 4B reads its width from the GGUF).
`bfi.dimensions`, `bfi.pooling` and `bfi.revision` name the recipe, so a host builds its
store's fingerprint from what the engine says; `support().embedding` has the same recipe
before the first `embed`, and `support().embeddingModels` the recipes of the models with their own. Inputs are cut at 1024 tokens (tail first,
end token kept); the entry of a cut input says so in `cut_tokens`, the number of tokens left out.
**Do not mix hosts or revisions in one index**: keep one index per host and `revision`, and embed
queries with the same host and revision its vectors have. Qwen3-Embedding 0.6B is `r3-web` here and `r3` in `bfi-node`: the vectors for the
same text and file differ slightly (least cosine 0.999126 in CI run 51892444900). Vectors this
package stored as `r3` before `r3-web` are browser ones under the native label: embed them again.
By the code, the cause of the difference is that the browser build has no integer kernels and
multiplies by the activations as they are, where the native engine rounds them to 8 bits; that has not
been measured.

Bonsai and all other models using `support().embedding` now use `r4-web` here and `r4` in
`bfi-node`. Rebuild browser indexes from the original text. Relabelling an old `r2` vector
would allow new queries to search incompatible vectors.

It needs a `qwen3` model (the other families reject with `engine_error:`) on the CPU — create the engine with `{ backend: 'cpu' }`,
or use an `auto` engine whose `backend` is `cpu` after the load;
a model on the GPU rejects `engine_error:` because its kernels read back logits only. It
claims the engine like `chat` (`busy:` while another command runs) and `bfi-node` has the
same method.

### Prefix reuse: `reusedPrefixTokens`

Every `chat` result carries a top-level `reusedPrefixTokens`: how many prompt
tokens were served from the prefix cache instead of being prefilled (0 on a
miss, or with `prefixCacheBudgetBytes: 0`). The same number is reported as
`usage.prompt_tokens_details.cached_tokens`. With `kvPageTokens` above 0 it is
always a whole number of pages.

When the memory to restore a cached prefix, or to keep a copy of this conversation, cannot
be had, the answer is computed without it and the result carries `prefixCacheError`, a text
that says why. When the turn fails as well, its error's message ends with that text. An
aborted turn's message stays `aborted`, and the next answer's result carries the text.

### Speculative decoding

Load a small **draft model** beside the target, then ask for it per request:

```ts
const info = await engine.load(targetRes.body!, targetBytes, onProgress, {
  draftModel: { chunks: draftRes.body!, totalBytes: draftBytes }, // same source shape as the primary
});
// info.draftModel = { loaded: true, arch, params } | { loaded: false, refused: "draft_vocab_mismatch: …" }

const final = JSON.parse(await engine.chat(JSON.stringify({
  messages: [{ role: "user", content: "Hi" }],
  temperature: 0,
  speculative: { draftLen: 4 },          // absent or 0 = plain decode; capped at 16
}), onChunk));
// final.speculative = { proposed, accepted }   (present when speculation ran)
```

- **Algorithm.** Each round the draft proposes `draftLen` tokens greedily; the
  target scores them in one batched pass and keeps the longest prefix it agrees
  with, plus its own next token. Both KV caches roll back to the accepted length.
  Greedy output is **token-identical** to plain decode. With `temperature > 0`
  the standard rejection rule is used (accept with probability p(draft), else draw
  from p without the draft token), so the output distribution is the target's.
- **Vocabulary.** The draft must share the target's tokenizer (same size, same
  pieces per id). Otherwise `load` still succeeds, `info.draftModel.refused`
  starts `draft_vocab_mismatch:` and requests run non-speculatively
  (`speculativeDisabled: "no_draft_model"`).
- **Streams.** The draft's bytes are read right after the primary's; progress
  restarts at 0 for the draft. A draft stream that fails to load is also reported
  as `refused`, never as a failed load.
- **Recurrent-state models** (qwen35) cannot roll back mid-sequence: speculation
  is disabled for them (or when the draft is recurrent) and the result carries
  `speculativeDisabled: "recurrent_state"`.
- **Speed.** The CPU verify is one batched `forward_each` pass. The WebGPU path
  currently verifies position by position (its kernels return the last row only),
  so it is correct but not yet faster than plain decode.

### `info.fallback`

`info.fallback` is present whenever an `auto` engine loaded the file on the CPU, so also with every
model on a machine without a GPU. Its `code`:

| Code | Why the model is on the CPU |
|---|---|
| `no_gpu` | no GPU was found: the machine, the browser or this build offers none. That may be normal, but a GPU whose driver is missing or cannot be loaded looks the same (wgpu does not tell them apart) |
| `gpu_unavailable` | there is a GPU, and it did not open (`detail` is the error) |
| `unsupported_architecture`, `unsupported_type` | the GPU loader does not run this family, or a matrix of this type |
| `gpu_buffer_limit`, `adapter_refused` | a matrix, or a merged adapter target, is over the device's largest buffer |

The choice is made from the file's header. A GPU that runs out of memory after that, during the
upload or for the KV cache, still fails the load under `auto`, with `gpu_out_of_memory:`: the
bytes are read once, so the host loads the file again on a `cpu` engine.

### The model families on the CPU

`s.backends.cpu.architectures` lists the families a load accepts. For each but `glm4moe`, real files were run
here and in the native engine with the same answers (`scripts/family-check.mjs`), and the native
engine was compared with llama.cpp (`bench/arch-parity.mjs`). What to know about them:

- `mamba` covers Mamba-1. The F16 Mamba-130M base checkpoint has no chat template.
  Every layer uses fixed recurrent state. See `BfiContextShape` for the sequence budget.
  Mamba-2 and Mamba-3 are unsupported.
- `llama` also covers Mistral files. That check ran a small base model whose file has no chat
  template (TinyMistral 248M), so no Mistral chat model has been checked.
- `qwen35` was checked with Qwen 3.5 0.8B and with Bonsai 2 at 2B and 4B, no larger file. Bonsai 2
  thinks before every answer and no request option turns that off, so give it room in `max_tokens`.
  The check of those two takes about half an hour and runs on branches, not on every push to main.
- `qwen3moe` (mixture of experts) is checked here with one small model, 4 experts of 0.6B, on the start
  of one long answer; how it ends a short one is not checked. All of a model must fit in the 4 GiB
  a browser gives here, so Qwen3 30B-A3B does not load: it was run in the native engine only.
- `glm4moe` (GLM 4.5 to 4.7) is listed because the loader is the one `bfi-node` has. Its real files are far
  larger than 4 GiB, so `load` refuses them here with `cpu_memory_exceeded:`. GLM 4.5 Air was run in the
  native engine only: with one of two K/V types it gave llama.cpp's text
  on each of two prompts, and with the other type another text that made sense too.
- The template in Microsoft's Phi-3 files has no system role and drops system messages. Put such
  text in the first user message.
- An answer ends at any token the vocabulary marks as an end of turn (`<|im_end|>`, `<|end|>`,
  `<end_of_turn>`, …), not only at the EOS token.

### The same model on a desktop

A file with quantized weights may answer differently on the CPU of a browser and of a desktop where
two tokens are nearly equally likely: the AVX2 and NEON kernels a desktop runs for such weights
round activations to 8 bits, the browser's do not.

### Errors

`Error.message` starts with a stable prefix:

| Prefix | When |
|---|---|
| `webgpu_unavailable:` | `create({ backend: "webgpu" })` with no `navigator.gpu` / no adapter, or the browser did not open the GPU within about 25 s, or the device was lost (create a new engine) |
| `gpu_out_of_memory:` | the GPU has no memory left for the weights, the smallest KV cache or a turn. The file is not at fault: load it on a `cpu` engine now, try the GPU again later. A failed `load` has freed what it placed. A lost device stays `webgpu_unavailable:`, a buffer over the device's limit `gpu_buffer_limit:` or `adapter_refused:` |
| `gpu_buffer_limit:` | a matrix of the file is over the device's largest buffer (names the tensor): this GPU cannot hold it, whatever is free. `auto` loads such a file on the CPU |
| `cpu_memory_exceeded:` | CPU backend: packed weights + KV cache + working set exceed wasm32's 4 GiB (lower `kvBudgetBytes`) |
| `unsupported_type:` | a tensor type the WebGPU engine cannot run (names the tensor); WebGPU runs `Q1_0`, `Q8_0`, `F16`, `F32` matrices |
| `context_exceeded:` | the prompt does not fit the loaded context |
| `draft_vocab_mismatch:` | reported in `info.draftModel.refused` (not thrown): the `draftModel`'s vocabulary is not the target's |
| `adapter_refused:` | the `loraAdapter` does not fit the base (architecture, missing target, rank or shape mismatch), uses an unsupported PEFT option, has no `chunks`, or (WebGPU) has a merged target over the device's buffer limit |
| `embedding_refused:` | `embed` with a file whose header asks for another pooling than the last token's (or whose `pooling_type` is negative or not an integer), or names an end token outside its vocabulary, or names no end token, a chat's, or another than its model's, or whose matrices are not all of the type its model is embedded with (or that holds no matrix), or whose `embedding_length` is not the width of its model's vectors. The same model still chats |
| `aborted` | `signal` fired, or `unload()` during `chat` |
| `invalid_request:` / `not_loaded:` / `busy:` / `load_failed:` / `engine_error:` | malformed request or a conversation the model's chat template refuses (`invalid_request: prompt_refused: ` and the template's reason), chat before load, concurrent call, bad/truncated GGUF or an architecture this backend does not list in `support()`, other engine failures |

### Memory (WebGPU)

Weights stay packed on the GPU, one buffer per tensor (Bonsai 8B ≈ 1.15 GB,
1.7B ≈ 0.25 GB). The KV cache is f16 when the adapter has `shader-f16`
(else f32), budgeted at `kvBudgetBytes` total (default 2 GiB). If allocation
fails, `load` halves the context down to 2048 tokens, then rejects with
`gpu_out_of_memory:` if the memory is full. `contextTokens` reports
what was allocated: at the default budget with f16, Bonsai 8B / 4B ≈ 14 336
tokens and 1.7B ≈ 18 688 (f32: 7 168 / 9 216). The formula is in
`docs/PRD-bfi-web.md` §6. The host streams the file;
bfi-web holds at most the header plus one tensor in wasm memory while loading.

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](https://github.com/SeanHogg/builderforce-inference/blob/main/LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](https://github.com/SeanHogg/builderforce-inference/blob/main/NOTICE.md) has the wording to paste, and says where work by others is credited.

Parts are ported from ggml, llama.cpp and ik_llama.cpp: any copy must also keep
the notices in [THIRD_PARTY_NOTICES](https://github.com/SeanHogg/builderforce-inference/blob/main/THIRD_PARTY_NOTICES),
which cover the Rust crates in the binary too. All three files are in the npm package.
