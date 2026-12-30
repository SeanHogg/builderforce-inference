# Mixture-of-experts models, and models larger than memory

Status: design. Nothing here is built yet.

Every figure is labelled **computed** (arithmetic on known sizes), **estimated** (a judgement) or **measured**.

## Goal

1. `bfi` runs MoE models on the CPU, with the same output rule as every other family: as close to the float weights as llama.cpp is (`bench/parity-verdict.mjs`).
2. A model whose file is larger than the machine's memory loads and answers. It is slower, it says so, and it never pushes the machine into swapping.

Not in scope: experts on the GPU, MTP blocks (skipped at load), DeepSeek V4 (`deepseek4`: a different attention, its own design), MoE in the browser (wasm32 has 4 GiB).

## Models

| `general.architecture` | Models | What it adds to a dense family |
|---|---|---|
| `qwen3moe` | Qwen3 30B-A3B, 235B-A22B | softmax router, normalised weights, no shared expert |
| `glm4moe` | GLM 4.5, 4.5 Air, 4.6, 4.7 | sigmoid router with a selection bias, shared expert, leading dense layers, Q/K/V biases, optional Q/K norm; the FFN's pre-norm is called `post_attention_norm` |
| `deepseek2` | DeepSeek V2, V3, R1; GLM 4.7 Flash | multi-head latent attention (MLA), softmax or sigmoid router, shared expert, leading dense layers |

The reference is llama.cpp `b13628`, the release the parity harness pins: `src/llama-graph.cpp` (`build_moe_ffn`) and `src/models/{qwen3moe,glm4-moe,deepseek2}.cpp`.

## The expert layer

One module, `crates/bfi-models/src/moe/`, used by every family. What differs is data:

```
MoeSpec { n_expert, n_used, gating: Softmax | Sigmoid, normalise: bool, scale: f32,
          bias: bool, n_shared: usize, n_dense_lead: usize, n_ff_exp: usize }
```

A layer's FFN is `Dense(DenseFfn)` or `Moe(MoeFfn)`. For each token row `h` of the normed input:

1. `logits = router · h`; `probs = softmax(logits)` or `sigmoid(logits)`.
2. Choose the top `n_used` of `probs + bias`. The weights are the **unbiased** `probs` of the chosen. Equal scores go to the lower expert index.
3. If `normalise`: divide by their sum, clamped below at `6.103515625e-5`. Then multiply by `scale` unless it is 0 or 1.
4. Output = Σ weight · expert(h), plus the shared expert's FFN of `h`.

Rules:

- **A token's bits do not depend on its batch.** Tokens are grouped by expert, so each expert runs once per layer over the rows that chose it. The results are kept apart and summed per token in the order its experts ranked, never in the order experts ran.
- `expert_group_count > 1`, a gating function other than the two, and any bias a family does not declare are refused by name from the header.
- The router stays in the precision the file has. LoRA targets on expert tensors are refused by name.

## Where experts live

`ExpertStore` is the only way the layer reaches expert weights:

```
trait ExpertStore: Send + Sync {
    /// The weights of `experts` of `layer`, all usable until the returned handles drop.
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>>;
    /// How many experts `get` can hand out at once. The layer asks in waves of at most this.
    fn capacity(&self, layer: usize) -> usize;
}
struct Expert { gate: Tensor, up: Tensor, down: Tensor }
```

- **`ResidentExperts`**: every expert placed at load through the backend's `upload_quant`, so it gets the reordered layout the fast kernels read.
- **`PagedExperts`**: experts are read from the file when a token needs them and kept in a cache with a byte budget.

An expert is one slice of each of `ffn_{gate,up,down}_exps.weight` (`[n_expert, rows, cols]`), so it is a contiguous range in the file.

### Paging

- **Read with positioned reads, not a memory map.** The budget is then ours. A map leaves eviction to the system, which on Windows also evicts the KV cache and the dense weights.
- One `get` reads all its missing experts at once, several reads in flight, because NVMe needs queue depth to reach its rated speed.
- Eviction is least-recently-used with a use count, so experts that are popular across topics survive one unusual prompt. An expert in use is never evicted.
- Everything that is not an expert stays resident: embedding, attention, norms, routers, shared experts, dense layers.
- A read error fails the request with the file and tensor named. It is never retried silently and never yields zeros.

### Choosing

`BFI_EXPERT_MEMORY`: unset or `auto`, `all`, or a size such as `24GiB`.

`auto`: when weights + KV + working set fit the memory available now, less a reserve, experts are resident. Otherwise they are paged, with what is left as the budget. A budget too small for one token's experts of one layer is refused with the size it needs. The load log and `/api/ps` say which, the budget, and the hit rate.

### What to expect

Bytes of routed experts one token reads, at about 4.5 bits per weight (**computed**):

| Model | File | Expert bytes per token |
|---|---:|---:|
| Qwen3 30B-A3B | 18 GB | 1.0 GB |
| GLM 4.5 Air | 68 GB | 3.5 GB |
| Qwen3 235B-A22B | 140 GB | 8.0 GB |
| DeepSeek V3 | 400 GB | 11.5 GB |

Decode speed from disk is about `drive speed / (expert bytes × miss rate)`. At 4 GB/s and half the experts cached that is 2.3, 1.0 and 0.7 tokens per second for the last three (**estimated**: DeepSeek V3 on 64 GB would miss far more often than half). The hit rate decides everything and is **unmeasured**. It is the first thing to measure.

Smaller weights help twice: fewer bytes per expert and more experts in memory.

## Files in several parts

Large GGUFs come as `name-00001-of-0000N.gguf` with `split.count`, `split.no` and `split.tensors.count`. `GgufFile` opens the first part and finds the rest beside it. Callers see one header and one set of tensors. A missing or foreign part is an error that names it.

## Tokenizers and templates

`tokenizer.ggml.pre` values these files use (`deepseek-llm`, `deepseek-v3`, `glm4` and others) must be exact. Today an unknown name falls back to GPT-2 with a warning, which gives wrong tokens.

## Order

| Step | Contents |
|---|---|
| 1 | The expert layer, `ResidentExperts`, `qwen3moe`, `glm4moe` |
| 2 | Files in several parts; positioned reads of part of a tensor; `bfi pull` of every part |
| 3 | Tokenizers and chat templates |
| 4 | `deepseek2` with MLA |
| 5 | `PagedExperts`, `BFI_EXPERT_MEMORY`, `/api/ps`, `bfi fit` |
| 6 | Measure on a 64 GB PC with an NVMe drive: hit rate, tokens per second, memory held |

Steps 1 to 3 touch different files and run in parallel. Step 5 is done when a model larger than the machine's memory answers correctly, with the memory it holds inside its budget.
