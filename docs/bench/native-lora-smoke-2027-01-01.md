# Native base+LoRA smoke — 2027-01-01

One machine, the real `@seanhogg/bfi-node` `BfiEngine` (native addon rebuilt from this
working copy: commit `793a93f`, crates dirty — the uncommitted adapter stream-boundary
changes in `crates/bfi-engine/src/adapter.rs` / `loader.rs` are in the addon used).
Script: `bench/native-lora-smoke.mjs`; raw record: `target/native-smoke/results.json`.

Machine: Windows 11 (win32/x64), AMD Ryzen 7 7735HS, 62.8 GiB RAM. CPU backend, SIMD on,
8 threads. Everything ran on the CPU (`BfiEngine.create({ backend: 'cpu' })`); fit is the
CPU plan by contract.

## Artifacts (all under `target/native-smoke/`)

| What | Identity | SHA256 |
| --- | --- | --- |
| Base GGUF | `unsloth/Qwen3-0.6B-GGUF` @ `50968a4468ef4233ed78cd7c3de230dd1d61a56b`, `Qwen3-0.6B-Q8_0.gguf`, 639,447,744 B (the `qwen3` pin of `bench/models.mjs`; Q8_0 conversion of the lora-check base `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`) | `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c` — matches the Hub LFS oid and the `models.mjs` pin |
| Adapter config | `phh/Qwen3-0.6B-TLDR-Lora` @ `0f39534202828516c2645f1aeb8c5e9e9a0f6801`, `adapter_config.json`, 769 B (lora-check adapter pin) | `c6fbcc477ee5e7e37ffa10129d7bebfc0e7f16b37152f61915b9e3ed8af3ee61` (not LFS on the Hub; recorded, not Hub-verified) |
| Adapter weights | same revision, `adapter_model.safetensors`, 4,602,248 B | `05246882d23ac9824d92c773ebe7776a2e466c9f28d2cddf9c201f440004123a` — matches the Hub LFS oid |

Adapter config: plain PEFT LoRA, `r=8`, `lora_alpha=32` (scale 4), targets `q_proj`, `v_proj`
→ 56 tensors on 28 layers; `base_model_name_or_path: Qwen/Qwen3-0.6B`.

## What ran

1. `BfiEngine.fit(base, { loraAdapter: { dir, architecture: 'qwen3' } })` — header-only CPU plan.
2. Base-only `load` (stream + `modelPath`), then the greedy coding prompt
   (`temperature: 0`, `max_tokens: 160`, "Write a Python function quicksort(xs)…").
3. Base+adapter `load` (`modelPath` + `loraAdapter: { chunks, totalBytes, config, architecture }`,
   the safetensors streamed before the base per the contract), same prompt, same engine settings.
4. A separate 2048-token generation on the adapted model, aborted from the first chunk's callback.

## Results

fit report (`device: cpu`, `fits: true`, `unknowns: []`, `contextTokens: 9216`, `kvDtype: f32`):

- `needBytes` 3,279,183,872 of `budgetBytes` 33,704,488,960
- `weightsBytes` 633,495,552; **`loraAdapterBytes` 4,602,248** (the safetensors held while
  merging — the file's exact size); **`loraMergeBytes` 258,736,128** (F32 growth of the 56
  merged targets over the packed weights)
- `kvCacheBytes` 2,113,929,216; `workingSetBytes` 268,435,456; recurrent/step 0

Loads: base-only info has no `loraAdapter`; adapted load reports
`loraAdapter: { targets: 56, rank: 8, scale: 4 }` — rank and scale match `r` and `alpha/r`.

Prompt runs (160 completion tokens each, 26 prompt tokens, `finish_reason: length`):

| Run | TTFT | total | decode |
| --- | --- | --- | --- |
| base-only | 1,344 ms | 21.5 s | 7.9 tok/s |
| base+adapter | 1,094 ms | 21.8 s | 7.7 tok/s |

Both completed; the adapted output diverges from the base's after the first sentence (the
merge changes the weights). Outputs are recorded verbatim in `results.json` (`baseRun.text`,
`adaptedRun.text`); neither is graded.

Abort: the 2048-token generation rejected with exactly `aborted` after its 1st chunk,
221 ms after the call.

All 14 assertions in the script passed (see `results.json.checks`); exit code 0.

## Limitations

- Metrics are single runs on one machine with the OS otherwise idle-ish; TTFT/decode are
  wall-clock over the JS boundary, not engine-internal timings. No quality ranking: the two
  outputs' difference shows the merge took effect, not that either is better.
- `loraAdapter.dir` is a `fit`-only option; `load` takes the adapter as a stream, so the
  load path exercised the (new) adapter/base stream boundary, not the `dir` read.
- Only the CPU backend was run; GPU (`webgpu`) merge and `auto` fallback were not exercised.
- The prompt ends at `length` (160 tokens), so the stop-token path was not exercised.
- The user's default model store was not touched; all downloads are under
  `target/native-smoke/` (`models/`, `adapter/`, `results.json`, `run.log`).
