# Mixture-of-experts models, and models larger than memory

Status: steps 1 to 5 are written. CI compares `qwen3moe` (a small whole model, 4 experts) and `glm4moe` (the first three blocks) with llama.cpp; `deepseek2` has its comparison jobs but no result yet. No full-size model has been run, and paging has not run on a real model yet (step 6).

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

- **A token's bits do not depend on its batch.** Tokens are grouped by expert, so each expert runs once per layer over the rows that chose it. Experts always run in ascending index, whatever the wave size, and each adds its weighted result straight into its tokens' rows. A token's sum is therefore always in ascending expert index, and no buffer grows with tokens × experts used. (llama.cpp sums in rank order, a difference of rounding only.) A whole prompt goes through a layer in one pass, so a paging store reads each expert at most once per layer.
- `expert_group_count > 1`, a gating function other than the two, and any bias a family does not declare are refused by name from the header.
- The router stays in the precision the file has. LoRA targets on expert tensors are refused by name.

## DeepSeek's attention (MLA)

`deepseek2` compresses keys and values. For a normed row `h`:

1. `q = Wq_b · norm(Wq_a · h)`, or `Wq · h` in files without the two-step form (no `attention.q_lora_rank`, or a lite model). Per head it splits into `q_nope` and `q_pe`, and only `q_pe` is rotated.
2. `[c, k_pe] = Wkv_a · h`; `c = norm(c)`; `k_pe` is rotated. One `c` and one `k_pe` serve every head.
3. Each head asks in the compressed space: `q' = [Wk_b[head] · q_nope, q_pe]`, scored against `[c, k_pe]`. The weighted sum of `c` then goes through `Wv_b[head]`, and all heads through `Wo`.

**The cache holds `[c, k_pe]` once per position**, in one key/value head. The values are the first `kv_lora_rank` numbers of the same row, so they are not stored again. DeepSeek V3 at F16 (**computed**): 70 KB per position, 0.54 GiB at 8,192 positions. Storing every head's keys and values would take 5.0 MB and 38 GiB. This is what lets it fit beside the experts.

- **Attention runs on the kernel every family uses, unchanged.** In the compressed space this is attention with one key/value head and rows of `kv_lora_rank + n_rot` numbers. The cache is given as both keys and values, and only the first `kv_lora_rank` numbers of each output row go on to `Wv_b`. The summed `k_pe` part is wasted: 64 of the 576 value adds per position and head on V3, 11% (**computed**). A kernel with a value width of its own would save that, at the cost of a second path through the prefill, window and packed-cache code.
- The score scale is `mscale² / sqrt(key_length_mla)` with llama.cpp's YaRN rule for this architecture, not `1 / sqrt(row length)`. The kernel applies the latter, so `q'` is multiplied by the ratio of the two first.
- Older files that hold `attn_kv_b` unsplit are split per head at load and then run the same way. The value half keeps the file's type. The key half is used transposed, which no packed type can be, so it is kept as F32: the file's exact values, but more memory. That is 4.2 MB per layer on V2 Lite and 34 MB on V3, 2.0 GB over its 61 layers, 1.8 GB more than the same rows in Q4_K (**computed**). The load reports it, and `weight_memory` counts it from the header.
- **A long prompt goes through in blocks of tokens.** In the compressed space every head has a whole row per token. For a prompt of 32,768 tokens of GLM 4.7 Flash, holding them all would take 5.3 GiB (**computed**). Keys, queries and weighted rows are therefore made for one block at a time, of at most 64 MiB (`BLOCK_BYTES`), and only the heads' outputs are kept for the whole prompt: 20 KB per token on GLM 4.7 Flash and 64 KB on V3 (**computed**). A token's bits do not depend on the block. The block and the outputs are in the plan (`attention_memory`). The size of the block is **unmeasured**.
- Each head's matrix is a matrix product of its own: 2 × 128 per layer on V3, 15,616 per token. Each makes its own buffers, and may take the lock behind the choice of its kernel. What that costs is **unmeasured**; step 6 profiles it.
- KV planning, `bfi fit` and `/api/ps` count the real row, not `2 · n_head_kv · head_dim`.

## Tensor types of the published files

llama.cpp's `Q4_K` needs rows of a multiple of 256 numbers. `ffn_down_exps` of GLM 4.5 Air and DeepSeek V2 Lite has rows of 1,408, so their `Q4_K_M` files hold about half of those tensors as `Q5_0` and the others as `Q8_0` (read from the headers).

A `Q5_0` block is 32 values of `(code - 16) × scale`, which a `Q8_0` block of the same scale holds exactly. So a load rewrites it as `Q8_0`, and the kernels of `Q8_0` serve it (`GgmlType::held`). llama.cpp's x86 kernels make the same sums for both types, in the same order. The cost is 34 bytes per block in memory instead of 22: 12.2 GB become 18.8 GB on GLM 4.5 Air (**computed**). Plans, `bfi fit` and the expert cache count the larger size. Disk reads use the file's.

Not read yet: `Q5_1` (V2 Lite's `Q5_K_M`), and `Q2_K` and `IQ4_NL` (GLM 4.5 Air's `UD-Q2_K_XL`, with some `Q5_1`).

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
- One `get` reads all its missing experts at once, several reads in flight, because NVMe needs queue depth to reach its rated speed. On Windows, reads through one ordinary file handle are expected to run one at a time (**unmeasured**), so each of up to 8 reader threads has a handle of its own. It is opened from the first handle and not by path, so it is the same file even when the path has been given another. Step 6 measures read speed at 1 and several in flight.
- The expert used least goes first, and of those the one used longest ago, so experts that are popular across topics survive one unusual prompt. A use counts half after 32 passes over the model, and at most 64 uses are counted, so that no expert stays for its past alone (both **unmeasured**). An expert in use is never evicted.
- Everything that is not an expert stays resident: embedding, attention, norms, routers, shared experts, dense layers.
- A read error fails the request with the file and tensor named. It is never retried silently and never yields zeros.
- The length and modification time of each part are taken when it is opened and compared after every read. A file that was written over in place gives an error that names it, not another model's experts. A change that leaves both the same is not seen.

### Reading ahead

**Not built.** Step 6 measures without it first.

A guess may only start a read early. The router still decides which experts run, so a wrong guess costs drive time and never changes output.

- **Next layer.** While layer `l` computes, guess the experts of layer `l + 1` by applying its router to layer `l`'s hidden state, and start reading the ones not cached. This overlaps reading with computing. It does not reduce the bytes a token needs, so it helps little when the drive is already the limit.
- **Drafted tokens.** Speculative decoding (`--spec-lookup`, `--draft-model`) checks several tokens in one pass, and a wave reads an expert they share once. This can reduce bytes per accepted token; rejected drafts add bytes.
- Reads for a guess yield to reads a token is waiting for, and a guessed expert never evicts one in use.

Both are **unmeasured**. Step 6 records, with each on and off: guess accuracy, bytes read per accepted token, tokens per second. A guess that does not pay stays off.

### Choosing

`BFI_EXPERT_MEMORY`: unset or `auto`, `all`, or a size such as `24GiB`.

`auto` asks two questions, and they count different things (`crates/bfi-runtime/src/expert_memory/choice.rs`):

1. **Resident or paged?** Resident when the load and a planned conversation fit in the room there is. The load is the weights, the working set, the runtime and a draft model's weights. The plan is the K/V of 4,096 tokens, or of the model's context if that is shorter, and a prefix cache whose size was given. The default prefix cache size is a limit nobody chose and an empty cache takes nothing, so it is not counted; a given size equal to the default cannot be told from it. The room is what is available now less a reserve of 2 GiB, or of half of it if that is less. The machine's share for models (75% of its memory) counts only when the system does not say what is available: the room is then half of that share. The reserve and the 4,096 are **unmeasured**.
2. **Refused?** Only when the load itself, with the least memory its experts can be paged through, is more than what is available. The plan and the reserve never refuse a load. When they do not fit, the experts get that least memory and one line in the log says that memory is short.

`bfi fit` uses the same two sums (`ExpertSizes::others` and `ExpertSizes::least`), on the context it is asked about and on the machine's share, which its output names. A load goes by what is available, so the two may differ.

**A conversation that outgrows its plan takes memory from the experts.** Before each pass the engine compares what the conversation takes with the plan, and lowers the budget by the difference. That is the K/V of every token kept, of all running sequences, the prefix cache, and the working memory of the tokens in this pass alone. A prompt pass, a step of a batch and an embedding all do this. The next `get` evicts down to it. When the conversation ends, the experts get the memory back. The limit: the budget never goes below one token's experts of one layer, so past that point K/V grows beyond what was available. A budget given as a size does not shrink.

A size too small for one token's experts of one layer is refused with the size it needs. A client of `bfi serve` gets either refusal as a 503, `cpu_memory_exceeded: <why>`. The load log and `/api/ps` say resident or paged, the budget, and the hit rate.

What is available:

- In a Linux container it is the group's limit less what its processes hold, when that is lower than the machine's figure. File pages the system caches for the group are not counted as held. Two limits: the group's tmpfs files and kernel memory count as free too, and a `MemoryMax` that systemd sets on a service is not seen.
- On macOS it is too high: `sysinfo` counts active pages, and has no figure without them except the free pages, which are few on any Mac. `auto` may then choose resident where paging would be better. A size in `BFI_EXPERT_MEMORY` avoids it.

**Switching models in `bfi serve`.** The held engine stays until the new one has loaded, so a failed load costs nothing. It goes first when it is on the GPU, when nobody can ask for it any more, or when the new model with experts would not fit whole beside it (`needs_the_room`, the first question above, read from the header). Otherwise the new model would be paged through what the old one left for as long as it is loaded. With a size in `BFI_EXPERT_MEMORY`, whole means everything but the experts, and that size. The load asks again what is available after the old model is gone. If it fails, the next request that names no model gets the old one back. A model with experts whose load would be refused even with all of the machine's memory does not get the held engine's place: it is refused, and the held one goes on. A dense model asks for the place only of an engine that pages its experts, since that one fills the memory there was; any other stays until the dense model has loaded.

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
| 5 | `PagedExperts`, `BFI_EXPERT_MEMORY`, `/api/ps`, `bfi fit`, `bfi bench` |
| 6 | Measure on a 64 GB PC with an NVMe drive: hit rate, tokens per second, memory held. Then reading ahead |

Steps 1 to 3 touch different files and run in parallel. Step 5 is done when a model larger than the machine's memory answers correctly, with the memory it holds inside its budget.
