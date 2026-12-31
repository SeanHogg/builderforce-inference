# @seanhogg/bfi-node

Run GGUF models inside a Node process, such as an editor's extension host, with no separate server.

```sh
npm install @seanhogg/bfi-node
```

- **CPU:** runs the `mamba`, `qwen3`, `qwen35`, `llama`, `gemma3`, `phi3`, `qwen3moe` and `glm4moe` families on every core,
  including PrismML's 1-bit **Bonsai**.
- **GPU:** runs `qwen3` files in selected formats on **native wgpu** (Vulkan; Metal on macOS).
- `support().backends.*.architectures` and `weightTypes` list what each backend accepts.

It exposes the same `BfiEngine` class as `@seanhogg/bfi-web` (Builderforce spec 34 §3.1), so a
host's `bfi` page engine takes either module.

Mamba-1 GGUFs use the CPU. The F16 Mamba-130M base checkpoint has no chat template.
Every layer uses fixed recurrent state. See `BfiContextShape` for the sequence budget.
Mamba adapters, Mamba-2 and Mamba-3 are unsupported.

The engine is `bfi-engine` — the state machine, load, chat and `contextFor` that
`bfi-web` runs in a browser. This crate is its napi face: one engine thread per engine
(the JS thread never decodes), a native support probe (a wgpu adapter, the machine's
RAM) and the pushed-chunk byte source that keeps one GGUF chunk in flight.

For dense Qwen3 files containing packed Q4_K or Q6_K matrices, including Q4_K_M,
select `backend: 'webgpu'` explicitly to try native GPU inference. Device buffer
limits still apply. Auto keeps these files on CPU and reports `gpu_opt_in` when
the GPU could accept them. The browser's GPU formats are unchanged.

## Performance

CPU load, Linux x64, AMD EPYC 9V45, 2 threads, median of 5, commit `d6183ba`. Download excluded
and the OS file cache was not flushed. [Loading results](https://github.com/SeanHogg/builderforce-inference/blob/main/docs/bench/model-loading-2026-12-27.md)

| File | Load | Peak memory |
|---|---:|---:|
| Bonsai-1.7B Q1_0 | 230.1 ms | 423.3 MiB |
| Qwen3-0.6B Q8_0 | 411.1 ms | 807.4 MiB |
| Qwen3-Embedding-0.6B Q8_0 | 388.3 ms | 801.2 MiB |

Streamed chat decode on a Ryzen 7 7735HS with integrated Radeon graphics, 2026-12-28, median tokens/s
of 3 requests. [Ryzen results](https://github.com/SeanHogg/builderforce-inference/blob/main/docs/bench/ryzen-2026-12-28.md)

| Model | CPU | GPU (Vulkan) | Winner |
|---|---:|---:|---|
| Qwen3-0.6B Q4_K_M | 73.46 | 37.97 | **CPU, 1.93×** |
| Qwen3-1.7B Q4_K_M | 28.87 | 15.61 | **CPU, 1.85×** |
| Qwen3-4B Q4_K_M | 11.90 | 7.27 | **CPU, 1.64×** |

Measure your own machine before choosing `webgpu`: discrete GPUs are not measured here. The GPU and load
figures come from test builds, not the published package.

For bfi against llama.cpp and ik_llama.cpp, see the
[engine comparison](https://github.com/SeanHogg/builderforce-inference#performance).

## API

```js
const { loadBfiNode } = require('@seanhogg/bfi-node');
const { BfiEngine } = loadBfiNode();            // or loadBfiNode('/path/to/bfi_node.node'); an addon
                                                // of another build throws with code 'addon_mismatch'

const support = await BfiEngine.support();      // wgpu adapter probe, never a device
support.backends.cpu.architectures;             // the GGUF general.architecture values load accepts: ['qwen3', 'llama', …]
support.backends.cpu.weightTypes;               // the GGML types its weight matrices may have: ['F32', …, 'Q4_K', …]
support.embedding;                              // embed()'s recipe: { revision, pooling, normalised }, before any load.
support.embeddingModels;                        // the same for each model with a recipe of its own: { 'qwen3-embedding-0.6b': … }
                                                // It does not say embed() is available: only a qwen3 model on the CPU embeds
const engine = await BfiEngine.create({ backend: 'auto' }); // 'webgpu' = the GPU via wgpu
const info = await engine.load(readableStream, totalBytes, onProgress, { kvBudgetBytes });
info.fallback;                                  // { code, detail }: why 'auto' runs it on the CPU; absent on the GPU
const completion = await engine.chat(JSON.stringify(request), (chunkJson) => {}, signal);
engine.unload();
engine.dispose();                               // stop the engine thread
```

**Do not mix hosts or revisions in one index**: keep one index per host and `revision` of
`embed()`'s response, and embed queries with the same host and revision its vectors have.
Qwen3-Embedding 0.6B is `r3` here and `r3-web` in `bfi-web`, whose vectors for the same text and
file differ slightly. Bonsai and all other models using `support().embedding` now use `r4`
here and `r4-web` in `bfi-web`. Rebuild native indexes from the original text. Relabelling
an old `r2` vector would allow new queries to search incompatible vectors.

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

**`modelPath`: weights read from the file.** Pass the absolute path of the file that the stream is
of (the first part of a model in several) and the engine compares the two headers, cancels the
stream and reads the weights itself. A path to another model is `load_failed:`; a file with the same
header and other weights is not noticed. `onProgress` then counts the bytes of the weights read, so
its total is not `totalBytes`.

A mixture-of-experts model that is larger than memory needs this: its experts stay in the file and are
read when a token uses them. `expertMemory` says how much memory they get: `'auto'` (the default),
`'all'`, or a size such as `'24GiB'`. What the model keeps for as long as it is loaded stays inside
`support().backends.cpu.maxMemoryBytes` either way. With `'auto'`, experts that are read from the file
may take more when the machine has it free, and give it back when other programs need it (not on macOS,
where the system says too much is free). In a Linux container or a systemd service with a memory limit,
give a size: not all that counts against the limit is seen. The prompt of a paged
model is computed up to 2,048 tokens at a time, that of a model with all experts in memory up to 512, and an
abort or `unload` ends such a pass within a layer of the model. A second `BfiEngine` in the process sees
only what the first left free, so beside a paged model its own can be refused, or keep the least memory
for its experts for as long as it is loaded: unload the first one before, or give the first a size.
`info.experts` says what was chosen, as of the load: `times.readers` is there, and what is
counted while tokens are made (`hitRate`, `bytesRead`, the other `times`) has not begun. Without a path,
such a model loads only when all of it fits, else it is `cpu_memory_exceeded:`. A prefix
cache is made smaller to stay inside the limit, and a draft model gets what is left or is refused. If the stream fails after the headers
were compared, the load goes on from the file. The families of these here are `qwen3moe` (Qwen3
30B-A3B) and `glm4moe` (GLM 4.5 to 4.7); `deepseek2` files, GLM 4.7 Flash among them, are refused, and the
`bfi` CLI runs them. Both full-size models ran in the native engine, not through this package.

GLM 4.5 Air keeps 368 KiB of K/V per token as F32, so the largest default `kvBudgetBytes` (2 GiB) serves
5,632 tokens. `kvDtype: 'q8_0'` serves about 21,000 in the same budget; a larger budget takes memory from the experts.

`await BfiEngine.expertSizes(path, { kvDtype })` says before a load what the experts of a model file take, from its
header alone: `{ architecture, totalBytes, memoryBytes, tokenBytes, minBudgetBytes, stepBytes, contextTokens }`, or `null`
for a model without experts. A host uses it to say whether the model fits, and whether its experts must be read from disk.
`contextTokens` is the context a CPU load with that `kvDtype` serves on this machine, the one `load` then reports;
`stepBytes` goes by it too. Without options both are those of a load without options.
Sizes do not mean that the model loads: `deepseek2` files have them too, and `load` refuses those.
Compare `architecture` with `support().backends.cpu.architectures`.

A file with quantized weights may answer differently on the CPU of a browser and of a desktop where
two tokens are nearly equally likely: the AVX2 and NEON kernels a desktop runs for such weights
round activations to 8 bits, the browser's do not. What was checked per model family, and what its
chat template leaves out, is in `bfi-web`'s README ("The model families on the CPU").

Other differences from `bfi-web`, all in the device record: the GPU is native wgpu (its real
limits and `shader-f16`); the CPU runs on rayon's pool, plans against half the machine's
RAM, and its default KV budget is a quarter of that share (512 MiB–2 GiB) rather than
wasm's 512 MiB. A panic inside the engine is the native twin of a wasm trap: the call
rejects with a `RuntimeError` and the engine is poisoned — create a new one.

A GPU with no memory left for the weights or the smallest KV cache rejects `load` with
`gpu_out_of_memory:`, and what the load had placed is freed: load the file on a `cpu` engine now
and try the GPU again later. Any other refusal is about the file. The other prefixes are in
`bfi-web`'s README.

When the driver ends the device instead, the error is `webgpu_unavailable:`. The process has one
native device and does not open another: until the app restarts, a new `webgpu` engine is refused
with the same error, and a new `auto` engine runs on the CPU (`gpu_unavailable`).

## Build

```sh
node crates/bfi-node/build.mjs                         # this machine → bfi_node.<platform>-<arch>.node
node crates/bfi-node/build.mjs --target aarch64-apple-darwin
node crates/bfi-node/smoke.mjs [model.gguf] [--backend webgpu|cpu|auto]
```

`bfi-node` is a workspace member but not a default one: it turns on bfi-core's `webgpu`
feature, which must not unify into the native `bfi` binary in a bare `cargo build`.

## License

MIT © 2026 Sean Hogg. You may use, change and sell this code.

- **If you use the code, attribution is required.** Any copy, or substantial part of it, must keep the copyright notice and permission notice in [LICENSE](https://github.com/SeanHogg/builderforce-inference/blob/main/LICENSE).
- **If you read it and build on its ideas, please credit it** with a link to this project.

[NOTICE.md](https://github.com/SeanHogg/builderforce-inference/blob/main/NOTICE.md) has the wording to paste, and says where work by others is credited.

Parts are ported from ggml, llama.cpp and ik_llama.cpp: any copy must also keep
the notices in [THIRD_PARTY_NOTICES](https://github.com/SeanHogg/builderforce-inference/blob/main/THIRD_PARTY_NOTICES),
which cover the Rust crates in the binary too. All three files are in the npm package.
