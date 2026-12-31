# Mixture-of-experts models, and models larger than memory

Status: steps 1 to 5 are written. CI compares `qwen3moe` (a small whole model, 4 experts) and `glm4moe` (the first three blocks) with llama.cpp; `deepseek2` (the first three blocks of GLM 4.7 Flash and of DeepSeek V2 Lite) passed the same comparison. Two full-size models have run: Qwen3 30B-A3B, with its experts in memory and read from disk, and GLM 4.5 Air, which is larger than the PC's memory ("What to expect"). Step 6 is open for the larger ones.

Every figure is labelled **computed** (arithmetic on known sizes), **estimated** (a judgement) or **measured**.

## Goal

1. `bfi` runs MoE models on the CPU, with the same output rule as every other family: as close to the float weights as llama.cpp is (`bench/parity-verdict.mjs`).
2. A model whose file is larger than the machine's memory loads and answers. It is slower, it says so, and it never pushes the machine into swapping.

Not in scope: experts on the GPU, MTP blocks (skipped at load), DeepSeek V4 (`deepseek4`: a different attention, its own design), paging in the browser (it has no file to read; a small `qwen3moe` model that fits whole in wasm32's 4 GiB is accepted there, and `scripts/family-check.mjs` compares one with the native engine).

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

- **A token's bits do not depend on its batch.** Tokens are grouped by expert, so each expert runs once per layer over the rows that chose it. Experts always run in ascending index, whatever the wave size, and each adds its weighted result straight into its tokens' rows. A token's sum is therefore always in ascending expert index, and no buffer grows with tokens × experts used. (llama.cpp sums in rank order, a difference of rounding only.) A prompt goes through in passes of at most 4,096 tokens (`bfi_models::in_passes`), so a paging store reads each expert at most once per layer and pass. The bits do not depend on where the prompt is cut.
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
- **A long prompt goes through in blocks of tokens.** In the compressed space every head has a whole row per token. For a prompt of 32,768 tokens of GLM 4.7 Flash, holding them all would take 5.3 GiB (**computed**). Keys, queries and weighted rows are therefore made for one block at a time, of at most 64 MiB (`BLOCK_BYTES`), and only the heads' outputs are kept for the whole prompt: 20 KB per token on GLM 4.7 Flash and 64 KB on V3 (**computed**). A token's bits do not depend on the block. The block and the outputs are in the plan (`step_memory`). The size of the block is **unmeasured**.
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
    /// Run `run` on each of them in that order, as soon as it is there. This is what a layer calls.
    fn each(&self, layer: usize, experts: &[u32], run: &mut dyn FnMut(Arc<Expert>) -> anyhow::Result<()>) -> anyhow::Result<()>;
    /// How many experts can be asked for at once. The layer asks in waves of at most this.
    fn capacity(&self, layer: usize) -> usize;
}
struct Expert { gate: Tensor, up: Tensor, down: Tensor }
```

- **`ResidentExperts`**: every expert placed at load through the backend's `upload_quant`, so it gets the reordered layout the fast kernels read.
- **`PagedExperts`**: experts are read from the file when a token needs them and kept in a cache with a byte budget. They stay in the file's own row layout, through `upload_table_vec`. Both layouts give the same bits.

An expert is one slice of each of `ffn_{gate,up,down}_exps.weight` (`[n_expert, rows, cols]`), so it is a contiguous range in the file.

### Paging

- **Read with positioned reads, not a memory map.** The budget is then ours. A map leaves eviction to the system, which on Windows also evicts the KV cache and the dense weights.
- **On Windows the reads go past the system's file cache** (`bfi_gguf::TensorReader`), so the system keeps no second copy of the experts and copies none. Such a read takes whole blocks of the file, into memory that starts on a block. So a reader has a buffer that is up to three blocks of 4,096 bytes larger than the largest projection, and hands out the part that was asked for. A drive or file system that refuses is read through the cache, and one line says so. A single read that the system refuses for lack of memory, or asks to have made through the cache, goes through it too, and the next one past it again. Other systems read through their cache.
- **An expert takes the memory of one that goes for it.** Each of its three reads carries a weight of the same type and shape that was evicted, and the new one is written over it. A weight that fits nowhere is freed before the reads are queued, and nobody else gets its room before it is free. The memory a job reads into is kept for the next job. So a cache that is full takes no memory from the system, as long as the experts of all layers have the same types and shapes. Where they differ, as in the `Q4_K_M` files above, a weight that finds no match is freed and the new one is allocated. The budget counts all of this from the start (`ExpertSizes`): a reader's buffer at its full size, and a spare weight as the expert it is for.
- **A paged expert is not reordered.** What a job read is copied once, into the expert's own memory, and `Q5_0` is converted to `Q8_0` on that way. That keeps the memory plan simple: no padding, no second buffer. No gain in speed was seen. **Measured** on 2026-12-30 with GLM 4.5 Air `Q4_K_M` and 14 GiB for its experts, in the second chat of one run each, which read 264 GB: 54.8 s of placing per reader with rows (build `7349b54`, other programs using 3.4 of 16 logical processors on average), 53.1 s with groups of 16 rows (`ea0f86a`, 2.0). What rows cost in the products themselves is **unmeasured**.
- **The main cost of placing was `Q5_0`.** Half of that model's `ffn_down_exps` are of that type, 18% of the 264 GB read. **Estimated**, with a plain copy at the 4.4 GB/s per thread seen on Qwen3 30B, which has no `Q5_0`: about 390 of the 438 s of all readers went to converting it, at 0.12 GB/s per thread. It went weight by weight then, and goes eight weights at a time now (`q5_0.rs`). **Measured** since: placing the first answer's experts takes 68 and 100 thread-seconds instead of 333 and 401, and tokens come 24 to 46 % faster, by the averages of two runs ("What to expect"; the run that was out of memory is left out).
- **A layer computes while it reads.** All missing experts of a wave are ordered at once, and each is computed as soon as it is there and those before it are done. They run in ascending order whatever order they come in, so the sums, and a token's bits, are those of a model in memory.
- A wave reads all its missing experts at once, several reads in flight, because NVMe needs queue depth to reach its rated speed. On Windows, reads through one ordinary file handle are expected to run one at a time (**unmeasured**), so each of up to 8 reader threads has a handle of its own. It is opened from the first handle and not by path, so it is the same file even when the path has been given another. Step 6 measures read speed at 1 and several in flight.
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

1. **Resident or paged?** Resident when the load and a planned conversation fit in the room there is. The load is the weights, the working set, the runtime and a draft model's weights. The plan is the K/V of 4,096 tokens, or of the model's context if that is shorter, with the rows it has ahead of them, and a prefix cache whose size was given. The default prefix cache size is a limit nobody chose and an empty cache takes nothing, so it is not counted; a given size equal to the default cannot be told from it. The room is what is available now less a reserve of 2 GiB, or of half of it if that is less. The machine's share for models (75% of its memory) counts only when the system does not say what is available: the room is then half of that share. The reserve and the 4,096 are **unmeasured**.
2. **Refused?** Only when the load itself, with the least memory its experts can be paged through, is more than what is available. The plan and the reserve never refuse a load. When they do not fit, the experts get that least memory and one line in the log says that memory is short.

`bfi fit` uses the same two sums (`ExpertSizes::others` and `ExpertSizes::least`), on the context it is asked about and on the machine's share, which its output names. A load goes by what is available, so the two may differ.

**A conversation that outgrows its plan takes memory from the experts.** Before each pass the engine compares what the conversation takes with the plan, and lowers the budget by the difference. That is the K/V of every token kept, of all running sequences, the prefix cache, and the working memory of the tokens in this pass alone. A prompt pass, a step of a batch and an embedding all do this. No pass is longer than the 4,096 tokens the plan counts (`PLANNED_CONTEXT`), so a longer prompt takes only its K/V from the experts, not the rows of all its tokens. `bfi fit` counts a pass by the same constant. A model on a GPU cuts its prompts itself. The next request for experts evicts down to it, or the thread described below if it looks first. When the conversation ends, the experts get the memory back. The limit: the budget never goes below one token's experts of one layer, so past that point K/V grows beyond what was available. A budget given as a size does not shrink.

**Other programs that need memory take it from the experts too** (`crates/bfi-models/src/moe/paged/pressure.rs`). A thread of the loaded model looks at what is available once a second, also between two answers. The experts may take what they hold and what is available, less the reserve their load used, and never more than was planned or less than they run in. What is over that goes at once, as far as nobody uses it. When memory comes free the budget rises to what the experts hold and half of what is free beside that, and by half of the rest at the next look: two models that look at the same moment see the same free memory, and would both have to give it back if each took all of it. glibc on Linux keeps freed blocks of this size. So before a budget is cut, the allocator is told to return them (`bfi_core::return_freed_memory`) and what is available is asked again: no expert goes for memory that is free already. With glibc, the memory of experts that went at one look may reach other programs only at the next: a shortage is answered within one to two seconds. The amount is not added to what a conversation takes, since that is missing from what is available already. The second, the half and the reserve are **unmeasured**, and so is what the allocator takes to return tens of GB. A budget given as a size has no such thread, nor has one on a system that does not say what is available.

**K/V in the host's memory grows with its sequence** (`crates/bfi-models/src/state/room.rs`). A sequence starts with rows for its first pass, and a pass that needs more makes them before it writes anything, up to the model's context. There are 256 rows ahead of the tokens, or an eighth more than the tokens once that is more: a row is copied 8 times at the most, on average, and at the most an eighth is too many. One tensor grows after another, so the old rows and the new exist together for one of them only; that second copy comes out of the reserve. When the memory cannot be had, the request ends in an error that names the size, and the sequence is as it was. K/V for the whole context would be 46 GiB for GLM 4.5 Air, and Windows counts what a program asks for, written or not.

**When the system refuses memory for an expert**, the reader gives its own buffer back to the system, then those that no reader uses at the moment, and tries again. Refused once more, it drops experts that nobody uses, 1/16 of those in memory or at least one. The buffers go first because the next job makes them again. What those experts took is off the budget from then on. Where a thread looks at the machine's memory (above), they get it back once two looks in a row find room for more than the budget is, and what other programs need still bounds it. Each time the system refuses again, twice as many looks are needed: a limit that applies to the process alone does not show in what is available. These waits are **unmeasured**. Without that thread it stays off for as long as the model is loaded, since nothing says when there is more. When none can go, the reader steps aside until another's job ends. Only that wakes it, not another reader that steps aside, so fewer and fewer read, down to one. The request fails only when every expert in memory is in use, no other read is under way and no dropped expert is about to be freed.

**Where a token's time goes** is counted in `moe/paged_times.rs`, in nanoseconds since the load: how long callers stood still for an expert that was not there yet, how long jobs waited for a reader, and how long readers read and placed them. Reading goes on while a caller computes, so only the first of the four is time a token lost. A job is one projection of one expert. Where reads go through the system's file cache, they include those it serves from there. `/api/ps` has the totals, and `bfi bench` those of its decode window, where the time not spent waiting is the time computing.

**The working memory of a pass is counted for every family** (`bfi_models::step_memory`): each token's hidden row, and the most a layer holds beside it, which is its attention's rows or its FFN's, whichever are more. Per token that is 40 KB on Qwen3 30B A3B, 150 KB on GLM 4.5 Air, 76 KB on GLM 4.7 Flash and 197 KB on V3, beside hidden rows of 8 to 29 KB (**computed**, for weight types with an integer kernel). An F16 or Q8_0 cache adds the F32 copy a long pass reads it from, of at most 64 MiB each for keys and values. That copy grows with the tokens kept, not with the pass, and is counted so in the plan and as a conversation grows. `tests/step_memory.rs` measures small models of each kind against the count. The tensors of MTP blocks are in the file and not in the weights' memory, except for `qwen35`, which loads them.

A size too small for one token's experts of one layer is refused with the size it needs. A client of `bfi serve` gets either refusal as a 503, `cpu_memory_exceeded: <why>`. The load log and `/api/ps` say resident or paged, the budget, and the hit rate.

What is available:

- In a Linux container it is the group's limit less what its processes hold, when that is lower than the machine's figure. File pages the system caches for the group are not counted as held. Two limits: the group's tmpfs files and kernel memory count as free too, and a `MemoryMax` that systemd sets on a service is not seen.
- On Windows it is the free RAM, or what is left of the RAM and the page file together when that is lower: the system promises programs no more than that.
- On macOS it is too high: `sysinfo` counts active pages, and has no figure without them except the free pages, which are few on any Mac. `auto` may then choose resident where paging would be better. A size in `BFI_EXPERT_MEMORY` avoids it.

**Switching models in `bfi serve`.** The held engine stays until the new one has loaded, so a failed load costs nothing. It goes first when it is on the GPU, when nobody can ask for it any more, or when the new model with experts would not fit whole beside it (`needs_the_room`, the first question above, read from the header). Otherwise the new model would be paged through what the old one left for as long as it is loaded. With a size in `BFI_EXPERT_MEMORY`, whole means everything but the experts, and that size. The load asks again what is available after the old model is gone. If it fails, the next request that names no model gets the old one back. A model with experts whose load would be refused even without the held engine does not get its place: it is refused, and the held one goes on. That counts what is available and what the held engine gives back (its weights, prefix cache and draft model), so memory that other programs use is not taken for free. A dense model asks for the place only of an engine that pages its experts, since that one fills the memory there was; any other stays until the dense model has loaded. The weights a LoRA adapter merges count as the CPU load holds them, in F32. A dense model that an earlier measurement sends to a GPU with its own memory (`BFI_BACKEND=fastest`) does not ask. One that was never measured does: the measurement loads it on the CPU first.

### In a host's process: `bfi-node`

`bfi-engine` has the same layer and the same choice (`place_experts`). A family is listed there (`streamed.rs`) after a full-size file of it has run with its output checked. `qwen3moe` and `glm4moe` are, both by a run of `bfi`, and by tests that hold the two engines to the same tokens on a toy. `deepseek2` is not yet, and its files are refused. What differs from `bfi`:

- **A host gives a stream, and a stream cannot be read again.** With `modelPath`, the file is opened with the code `bfi` uses, parts included. The stream's header must be the file's byte for byte, then the stream is cancelled and the weights are read from the file. A stream that fails from then on does not fail the load, and a draft's stream follows it as after an end. Another file with the same header is not noticed. Without a path, a model that fits loads from the stream, and one that does not is refused, with a note that a path would help when it would.
- **The host's memory limit is for what a model keeps.** The choice goes by what is available, as above. All experts in memory are never given back, so the whole model must then be inside the limit. So must the least it runs in when paged, or it is refused with the limit named. A size in `expertMemory` is inside it too.
- **Under `auto`, paged experts may be over the limit**, up to the room of the machine, since they give their memory back when other programs need it (`Limits::paged_room`). They get no more than all of them can use. On GLM 4.5 Air and a PC with 62.8 GiB, a limit of 31.4 GiB on them too left them 23.4 GiB and about 18 GiB unused: 0.57 to 0.60 tok/s, against 0.9 to 1.2 with the 39 GiB `bfi serve` gave them (**measured**; the new rule itself is not measured yet). Where the system does not say what is available, or says too much as on macOS (`bfi_core::AVAILABLE_MEMORY_IS_EXACT`), the experts would not learn of it in time, and the limit holds for them too. Linux has an exception that is not seen: in a control group, tmpfs files and kernel memory count as free, and a `MemoryMax` that systemd sets may be missed. There, give a size in `expertMemory`.
- **A second engine in the same process** sees only what the first left free. Beside a paged model of `auto`, its own model with experts can be refused, or stay at the least budget for as long as it is loaded: a budget never rises over what its load planned. Unload the first model before the second loads, or give the first a size in `expertMemory`.
- **The prefix cache and a draft model have their place inside the limit**, of a model with experts, in memory or not. Beside paged experts they share it with what the model never gives back: the least it runs in, and the buffers of all readers. A prefix cache whose size was given and the draft choose between memory and disk, as in question 1, and never refuse the target. The draft's header comes after the target, so it is expected to take its file's size and what the target takes beside its weights.
  - The prefix cache can shrink: it gets what the target and the draft leave, at most its size. One of the default size beside paged experts under `auto` gets at most half of what they could do without (**unmeasured**).
  - The draft gets what is then left, and what paged experts can do without. One that does not fit is refused, and the target runs without it.
- **A pass the load counts** is 4 tokens of a prompt, or a draft of at most 16 tokens and the token before it. `step_memory` counts it, and it decides whether a model loads and whether its experts are paged.
- **With paged experts, a prompt goes in passes of 2,048 tokens** (`crates/bfi-engine/src/cpu_passes.rs`). A pass reads each expert it needs once, so passes of 4 read most of the file again for every 4 tokens: about 1.2 s a prompt token on GLM 4.5 Air. **Measured** with a prompt of 1,101 tokens and 23 GiB for the experts: 1,280 s to the first token in passes of 4 here, 177 s in one pass in `bfi serve`, and the same answer. This engine takes 187 s since it has passes of 2,048 (36 GiB for the experts). In the pass of `bfi serve` the caller waited 7 s for experts, so what is left is computing. What such a pass takes beyond the counted one comes from the memory the load left free, then from the experts' budget, which has it back when the pass ends. It is the call `bfi` makes before each pass (`ExpertStats::give_up`), without `bfi`'s count of the K/V, for here the load has counted the K/V of the whole context. Where that is not enough memory, or the host's limit is met, the pass is halved until it fits, down to what the load counted: 4, or 16 with a draft.
- **With all experts in memory, a prompt goes in passes of 512 tokens**, by the same rule. In a pass of 4, with 128 experts and 8 a token, most experts that run get one row, and the kernels for several rows at once do not apply. **Measured** before this rule, in passes of 4, with Qwen3 30B-A3B, a prompt of 1,285 tokens and 8 cores: 179 to 203 s to the first token, against 80 s in `bfi serve`, whose passes are long. In passes of 512 it takes 44.5 s, with the same answer (one run); a prompt of 148 tokens takes 6.1 s where it took 17.3 s. Other lengths are not measured, nor is why `bfi serve` was slower in its one run. These experts lend no memory: a longer pass has only what the load, the prefix cache and a draft leave under the host's limit (what the machine has free is not checked, for it takes some tens of MB), and is halved until it fits. It never refuses a load or changes its context or its prefix cache. A draft model keeps passes of 4, since what it leaves free is the target's. So does a load with a LoRA adapter, whose changes `step_memory` does not count, and the browser, where an abort arrives only between two passes.
- **A stop ends a running pass** of a model with experts, wherever they are: it is asked for before each expert runs (`StoppableExperts`, `Session::stop_when`), so at least once in every layer that has experts. The sequence keeps the tokens it had before that pass. **Measured** on GLM 4.5 Air, 40 s into a prompt: it ended after 0.04 s. Other models, and a draft model, are asked between passes, which are short.
- `expertMemory` takes the values of `BFI_EXPERT_MEMORY` and goes before it. `info.experts` is the JSON of `/api/ps`.
- `BfiEngine.expertSizes(path, { kvDtype })` gives a host the sizes behind that choice before a load, from the header, also for the families that a load refuses. Its `architecture` says which family the file is. Its `contextTokens` and `stepBytes` are those of a CPU load with the same options: both go through one parser and one plan.
- The browser build has no paging code. It refuses both options and has no `expertSizes`.

### What to expect

Bytes of routed experts one token reads, at about 4.5 bits per weight (**computed**):

| Model | File | Expert bytes per token |
|---|---:|---:|
| Qwen3 30B-A3B | 18 GB | 1.0 GB |
| GLM 4.5 Air | 68 GB | 3.5 GB |
| Qwen3 235B-A22B | 140 GB | 8.0 GB |
| DeepSeek V3 | 400 GB | 11.5 GB |

Decode speed from disk is about `drive speed / (expert bytes × miss rate)`. At 4 GB/s and half the experts cached that is 2.3, 1.0 and 0.7 tokens per second for the last three (**estimated**: DeepSeek V3 on 64 GB would miss far more often than half). The hit rate decides everything: for GLM 4.5 Air it was 0.34 to 0.39 with 14 GiB and 0.76 to 0.79 with 39 GiB. For the other two it is **unmeasured**.

**Measured** with `bfi` on one PC, Qwen3 30B-A3B Q4_K_M (18.6 GB), the same greedy text both ways:

| Experts | Tokens per second | Process memory | Hit rate |
|---|---:|---:|---:|
| All in memory | 5.6 to 5.9 | not noted | |
| `BFI_EXPERT_MEMORY=8GiB`, first run | 1.9 to 2.2 | 9.7 GB | 0.756 |
| `BFI_EXPERT_MEMORY=8GiB`, December 30, first answer | 3.4 to 3.7 | 9.3 to 9.4 GB | 0.710 |
| the same, second answer | 3.1 to 3.3 | | 0.750 |

The paged load took under 1 s. A download was writing to the same disk during the first paged run, so its speed is a lower bound. The runs of December 30 are four, of 80 tokens an answer, without the download.

**Measured** on December 30, 2026 on the same PC (Ryzen 7 7735HS, 62.8 GiB of memory, about 41 GiB free, an NVMe drive), GLM 4.5 Air Q4_K_M (73 GB, two files). Each run loads the model and asks two short questions (47 and 28 prompt tokens), 80 answer tokens each, with other programs using 2 to 11 of the 16 processors on average. The builds are `7349b54`, which converted Q5_0 weights one at a time, and `0da9983`, which converts eight. Two runs each, one before and one after the other build's:

| Experts | Build | First answer, tokens per second | Second answer | First token | Process memory |
|---|---|---:|---:|---:|---:|
| `BFI_EXPERT_MEMORY=14GiB`, `BFI_KV_TYPE=q8_0` | `0da9983` | 0.71, 0.65 | 0.62, 0.53 | 25, 28 s | 18 GB |
| | `7349b54` | 0.53, 0.45 | 0.36, 0.43 | 29, 32 s | 18 GB |
| `auto` (39 GiB) | `0da9983` | 1.08, 1.18 | 0.91, 1.09 | 27, 26 s | 44 GB |
| | `7349b54` | 0.86, 0.91 | 0.25, 0.88 | 31, 36 s | 43 GB |

- The text is the same in all runs of a K/V type (`auto` ran with the default, F32). It is also llama.cpp `b13628`'s, word for word, on the first question with the Q8_0 cache and on the second with the F32 one. The other two answers differ from it, one from the first word on, and make sense too. How near the choices were there was not looked at.
- 24 of this file's 46 expert layers have `ffn_down_exps` in Q5_0, which becomes Q8_0 in memory. Converting it took most of the time that placing took: 333 and 401 thread-seconds in the first answers with 14 GiB before, 68 and 100 after.
- The answer with 0.25 tokens per second ran while other programs left 0.5 GB of memory free. Since `4cbc235` the experts give memory back then ("Choosing"). With that build another program took 6 GB during an answer: the budget went from 39.2 to 36.1 GiB in about 7 seconds, 1.8 GB or more was free at each look, 3 seconds apart, and the model kept its 1.2 tokens per second. Between two answers a program took 8 GB in 9 seconds; there the free memory fell to 1.0 GB before it was back at 2.0. Both times the whole budget was back within about 15 seconds of use.
- Experts stay in the file's rows. Grouping them as other weights are made no difference beyond the noise on this model, and cost Qwen3 30B about 5 % at 8 GiB.
- llama.cpp was run too, but with the PC out of free memory, so its speed is not compared here.

The first measurement of this model, before reads went past the Windows file cache and before the changes above:

| Engine | Tokens per second | First token | Process memory | Hit rate |
|---|---:|---:|---:|---:|
| bfi, `BFI_EXPERT_MEMORY=14GiB`, `BFI_KV_TYPE=q8_0` | 0.35 | 58 s | 18 GB | 0.34 to 0.39 |
| llama.cpp b13628, 4,096-token context | 0.53 | 71 s | 49 GB | |

- The estimate above is far off: it assumes that only the drive limits the speed. The drive gives 3.2 GB/s in blocks of an expert's size, but bfi read 0.8 GB/s, most of it from the Windows file cache, while the drive was nearly idle. Taking new memory for each expert costs about 40 % of the reading speed, which explains about 1 of the 3 seconds a token takes. Much of the rest was the conversion of Q5_0, as the timers beside the hit rate showed later.
- With the default budget (`auto`) this run ended in a refused allocation: the K/V of the whole 131,072-token context, 46 GiB, was allocated at once, which Windows counts in full. K/V grows with its sequence since then.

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
