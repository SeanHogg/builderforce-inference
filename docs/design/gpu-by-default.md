# GPU by default in `bfi serve`

Status: steps 1, 2, 3 and 6 are built. The GPU is opt-in: `BFI_BACKEND` names it, or is `fastest`, which measures. Steps 4, 5, 7, 8 and 9 are open. `bfi run` and `bfi serve` have run on one physical GPU, an integrated Radeon (see [First physical GPU](#first-physical-gpu)).

Every figure is labelled:

- **measured**: a run produced it.
- **computed**: arithmetic on known sizes.
- **estimated**: a judgement.
- **unmeasured**: nobody has a number yet.

## Goal

`bfi serve` uses the GPU when the GPU is faster on this machine for this model, says which device it chose and why, and stays up when the GPU fails. An unavailable device that was asked for by name is an error.

Not in scope: removing the cuda/rocm features, the per-op `GpuBackend`, or bfi-engine's `Runner`. See [Retire afterwards](#retire-afterwards).

## Where we are

There are two engines:

- **bfi-runtime `Engine`** (CPU): used by `bfi serve`, `bfi run` and `bfi bench`.
- **bfi-engine** (GPU through `Qwen3Resident`, or CPU): used by bfi-node and bfi-web. The resident path keeps weights, activations and KV on the device.

| Area | bfi-runtime (CPU) | Resident GPU |
|---|---|---|
| Architectures | qwen3, qwen35 hybrid, llama/Mistral, gemma3, phi3 | qwen3 |
| Weight formats | F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q1_0, PQ2_0, PTQ1_0, and Q5_0 held as Q8_0 | Q1_0, Q8_0, F16, F32, and Q5_0 held as Q8_0; natively also Q4_K and Q6_K (so Q4_K_M) |
| KV types | f32, f16, q8_0 | f32, f16 |
| Sequences | one `SeqState` per slot | one, held inside the model |
| `forward_each` | one batched pass | none; one forward per token |
| Embeddings | yes | refused |
| LoRA | yes | yes, merged on the CPU and uploaded as F16 |
| Prefix cache | whole snapshots and pages | `export_kv` / `restore_rows`, read back to the host |
| Rewind | yes, for KV-only state | yes: it only lowers `n_past` |

## One engine

bfi-runtime's `Engine` stays. It already has batching, the prefix cache, drafts, constraints, tools and metrics, and bfi-server's `ServeEngine` port targets it. The GPU arrives as another implementation of `bfi_models::Model`, plus a sequence state that need not live in host memory.

`Model::forward` is synchronous, and a browser cannot block. The resident decoder therefore keeps its async core (enqueue, then await one readback):

- Natively, a thin `Model` implementation blocks on that core.
- bfi-web keeps driving the async core through bfi-engine.

**Decided:** bfi-node stays on bfi-engine for now. It moves to bfi-runtime's `Engine` as its own step, after qwen3 works on the GPU through `Engine` and before the GPU is on by default (step 7 below). bfi-web then is bfi-engine's only host.

The resident decoder reads the same `Family` data as the CPU decoder. A new architecture adds data and, where needed, a new op. It does not add a branch per architecture. Weight formats stay rows in `RESIDENT_WEIGHT_TYPES`.

## 1. Sequence state and its capabilities

Today `SeqState` has public `k`, `v` and `recurrent` host tensors. bfi-prefix and `spec.rs` read them directly, so a GPU state cannot fit. The state becomes opaque and declares what it can do.

```rust
pub struct SeqState { pub n: usize, store: Box<dyn SeqStore> }

pub struct StateCaps { pub rewind: Rewind, pub snapshot: Snapshot }

pub enum Rewind {
    /// Drops tokens by moving the length back.
    InPlace,
    /// Cannot drop tokens (recurrent state).
    No,
}

pub enum Snapshot {
    /// Rows are host memory: a snapshot is a memcpy.
    Host,
    /// Rows are device memory: a snapshot is a device copy, and a readback to leave VRAM.
    Device,
    /// Cannot be copied out.
    No,
}

/// Where a sequence's memory lives. The CPU's tensors are one implementation.
pub trait SeqStore: Any + Send + Sync {
    fn caps(&self) -> StateCaps;
    /// The first `n` tokens, copied. `into_snapshot` moves the buffers instead.
    fn snapshot(&self, n: usize) -> Option<Box<dyn StateRows>>;
    fn into_snapshot(self: Box<Self>, n: usize) -> Option<Box<dyn StateRows>>;
    /// Bytes `snapshot(n)` would hold, so a caller can refuse before copying.
    fn snapshot_bytes(&self, n: usize) -> usize;
    /// Some rows of an `n`-token sequence on their own (a page), where the store can.
    fn can_page(&self, n: usize) -> bool;
    fn page(&self, n: usize, rows: Range<usize>) -> Option<Box<dyn StateRows>>;
    /// What a rewind cannot bring back, and putting it back.
    fn checkpoint(&self) -> Option<Saved>;
    fn roll_back(&mut self, saved: Saved) -> bool;
    fn clear(&mut self);
}

/// Snapshotted rows. They rebuild a state without the model.
pub trait StateRows: Any + Send + Sync {
    fn caps(&self) -> StateCaps;
    fn bytes(&self) -> usize;
    fn restore(&self, n: usize) -> SeqState;
    /// Pages laid end to end, `self` being the last.
    fn join(&self, pages: &[&dyn StateRows], n: usize) -> Option<SeqState>;
}

trait Model {
    /// Replaces `SeqState::allocate(&layout)`. Fallible: VRAM can run out.
    fn new_state(&self, n_ctx: usize) -> Result<SeqState>;
    /// What `new_state` will declare, known before one is allocated.
    fn state_caps(&self) -> StateCaps;
}
```

- **The length stays outside the store.** An in-place rewind only changes `n`, so a store has nothing to do for it.
- **A state given to the wrong kind of model is a typed error.** The CPU decoders ask for `state.host_mut()?`.

A recurrent snapshot covers the whole state at one point, not a range of rows. Such a state cannot be paged, so the paged cache keeps refusing it, as it does now.

### What each state declares

| State | Rewind | Snapshot |
|---|---|---|
| CPU, KV only | `InPlace` | `Host` |
| CPU with recurrent layers (qwen35) | `No` | `Host` |
| GPU, KV only | `InPlace` (the resident model has this today) | `Device` (export/import exist today; no device-side copy yet) |
| GPU with recurrent layers (not built) | `No` | `Device` |

### What the engine does with them

| Feature | Needs | Otherwise |
|---|---|---|
| Prompt lookup and draft-model speculation, target side | `InPlace`, or a snapshot of the recurrent part plus re-forwarding the accepted tokens (today's rule) | off |
| Draft model's own state | `InPlace` (today a recurrent draft is refused) | the draft is refused with an error, as today |
| Speculation at all | a batched `forward_each`; without it each verify costs one forward per token and gains nothing | off |
| Prefix cache, whole snapshots | `Host` or `Device` | off |
| Prefix cache, pages | the same, KV-only | whole snapshots |
| Reusing a finished sequence for its own prompt | `InPlace` | the prompt is snapshotted at prefill, as today for recurrent state |

**Off is visible.** The engine computes a feature report once, at load, from `StateCaps` and the options:

- **Log:** one line per feature that was asked for and is off, naming the feature and the reason. Example: `embeddings off: a model on the GPU gives logits, not hidden states`.
- **`/api/ps`:** `features: [{ name, on, reason }]`, every feature.
- **Metrics:** `specActive` and `prefixCacheActive`, so a slow run can be explained afterwards.
- A feature the user asked for explicitly (`--spec-draft`) that cannot run is an error at load, not an "off".

### Landing points

From the continuity session, checked against `5a078bb`:

| Place | Today | Change |
|---|---|---|
| `bfi-runtime/src/engine/mod.rs:306` (`embed_ids`) | `SeqState::allocate` with `n_ctx = ids.len()` | `model.new_state(ids.len())?` |
| `engine/mod.rs:344` (`GenSlot.state`) | holds a `SeqState` | type unchanged, contents opaque |
| `engine/prefill.rs:43` | `SeqState::allocate` | `model.new_state(model.n_ctx())?`. An out-of-memory error here goes to device fallback (section 6) |
| `engine/prefill.rs:57` | `state.is_rewindable()` | `caps().rewind` |
| `engine/draft.rs:31`, `:66` | holds and allocates the draft's state; checks `layout.n_recurrent == 0` | `new_state(n_ctx)?`; check `state_caps().rewind` |
| `engine/draft.rs:112` | `state.rewind(keep)` | unchanged call |
| `engine/forward_only.rs:28` | `SeqState::allocate` | `new_state` |
| `engine/spec.rs:148-199` | clones `state.recurrent`, assigns it back, or calls `rewind` | a `checkpoint()` / `roll_back(checkpoint, keep)` pair on the state. It returns how many tokens the state holds; the caller forwards the ones up to `keep` |
| `engine/generate.rs:253` | `state.rewind(prompt_len)` | unchanged call |
| `bfi-prefix` `snapshot.rs`, `paged.rs`, `lib.rs` | match on `Storage` and build `SeqState { n, k, v, recurrent }` | `snapshot` / `page` / `restore` / `join` / `snapshot_bytes`; the `Storage` matches move to bfi-models |
| `bfi-engine/src/runner.rs:111` (`restore`) and `cheap_snapshot`, `snapshot_bytes`, `is_recurrent` | match on GPU or CPU | read `StateCaps` and call the state |
| `bfi-runtime/src/fit.rs` | computes KV and recurrent bytes from header fields | keep the header-only path (it runs before a model loads). Add a test that it equals the allocated state's size for each fixture |

Two tests read state internals and will need an accessor: `draft.rs:84` (`kv_rows`) and the toy model in `decode_tests.rs`.

### Slots and a full device

A CPU state for the full context costs little until it is used, because untouched zero pages are not backed by memory. VRAM has no such rule: a full-context state occupies its full size at once. For a Qwen3-4B shape with 8,192 tokens that is about 1.2 GB (**computed**).

- **Slots are allocated at load, not per request.** bfi-server runs one generation at a time (the engine is behind a mutex), so the GPU starts with one slot. `generate_batch` runs its prompts through that slot in turn instead of allocating one each.
- **The slot's size is decided at load.** If weights plus one full-context slot do not fit, the context is reduced, as bfi-engine does today, and the load log says so. Below the smallest useful context (2,048 tokens, **estimated**) the load counts as "does not fit".
- **A request longer than the slot** is refused with the same context-exceeded error as on the CPU. It is not moved to the CPU, because the CPU model has been released.
- **A request that arrives while the slot is busy** waits, as today.
- So a request allocates no KV. The working buffers of a forward still come from CubeCL's pools and can run out: that fails the request, and the slot is reset.
- Prefix snapshots use what is left. When a snapshot does not fit, an older one goes, and if that is not enough the new one is not kept.

### Prefix cache on the GPU

- Size of KV for a Qwen3-4B shape (36 layers, 8 KV heads × 128, f16): 147,456 bytes per token, so about 147 MB for 1,000 tokens (**computed**).
- Keep recent snapshots in VRAM under their own budget, and read back to the host only on eviction. The time of a readback this size is **unmeasured**.
- `insert_owned` is free on the CPU because it takes the finished state's buffers. A GPU state's buffers are sized to the full context, so the cache must copy the used rows and release the rest.

## 2. Logits

### What crosses the bus today

`Qwen3Resident::forward` returns last-row logits, and `read_f32` copies all of them to the host.

| Vocabulary | Bytes per generated token (**computed**, vocab × 4) |
|---|---|
| 32,000 | 128,000 |
| 151,936 (Qwen3) | 607,744 |
| 262,144 (Gemma 3) | 1,048,576 |

- Verifying a k-token draft needs k + 1 rows. For Qwen3 with k = 8 that is 5,469,696 bytes (**computed**).
- Readback time is **unmeasured**. The scale to compare with is one host copy of a Qwen3 row: 40.8–44.0 µs (**measured**, recorded in `prefill.rs`).
- The copy is probably not the main cost. Each token also waits for the device to finish and for the map callback, whatever the size. A smaller readback does not remove that wait.

**So measure first.** Time a 4-byte and a full-row readback after the same forward on a real GPU. If the difference is under about 2% of the token time, skip the device sampler.

### What needs every logit on the host

| Case | Needs | On the device? |
|---|---|---|
| Greedy, no penalty, no constraint | the id of the maximum | **Yes.** Reads 4 bytes |
| Greedy with repeat or presence penalty | the values of the ids already seen, plus the best unseen id | **Yes.** Read the top `m + 1` ids and the values of the `m` distinct seen ids, then penalise on the host. Falls back to the full row when `m` is large |
| Temperature with top-k (and optionally top-p or min-p) | the top k values and the log-sum of the row at that temperature | **Yes.** Reads `k` pairs and one scalar. The scalar is needed because top-p accumulates probability normalised over the whole vocabulary. With a penalty, the seen ids change that sum too, so use the full row |
| Temperature with top-p or min-p, no top-k | an unknown number of candidates | **Partly.** Read the top 256 and the log-sum. If they do not reach `top_p`, or min-p would keep more, read the full row |
| Temperature alone | the whole distribution, in id order | No |
| Grammar `id(1) \| id(2)` | those ids' values | **Yes.** Gather them |
| JSON object, literal grammar, forced tool call; greedy | the best id whose text is allowed | **Partly.** Read the top 256 and take the first allowed one. If none is allowed, read the full row |
| The same constraints with temperature | the masked distribution, normalised over allowed ids only | No |
| Tools offered but not forced | no mask; the reply text is watched | as the sampling settings require |
| Greedy speculative verify | the maximum of each row | **Yes.** Reads k + 1 ids |
| Sampled speculative verify | `target()` for each row | as the row's sampling settings require |
| Prefix cache entries | the logits after the last token | read once per request at the end. Or store none and re-forward one token on a full hit, which `restore` already allows |

Rules for a device sampler:

- **Ties:** the host takes the lowest id among equal maxima, and orders equal weights by id. The device must do the same.
- **NaN:** the host's greedy choice never picks a NaN. A device that sees a NaN in the row falls back to the full row, so host behaviour decides.
- **One definition:** `sample::target` stays the only definition of the distribution. It takes "candidates plus log-sum" as an input form, with the full row as the general case. A test compares both forms on the same rows, including ties and NaN.

Order: ship with the full row (correct in every case), measure, then add greedy, then top-k.

## 3. The probe

**Built**, for `BFI_BACKEND=fastest` only: it runs at the first load of a model, when the cache has no answer. Until step 8 an unset `BFI_BACKEND` is the CPU and asks no driver for anything. A device named by `BFI_BACKEND` skips the probe.

### What it runs

1. **Screens that need no GPU work.** Any of these gives CPU, with that reason:
   - no adapter, or a software adapter;
   - an architecture, weight format or KV type the resident path lacks;
   - a file for embedding, or speculative decoding asked for;
   - weights plus the smallest useful KV do not fit the memory estimate. That is three quarters of the RAM for a GPU that shares it. A discrete GPU's free memory is not known before the load, so only its buffer limits are checked.
2. **Load on both devices.** Weights go to the CPU engine as today, and to the GPU. See [Memory while probing](#memory-while-probing).
3. **CPU warm-up, not timed.** One 64-token prefill chunk and one decode step, to bring the weights into memory.
4. **CPU prefill, timed.** Up to 4 chunks of 64 tokens.
5. **CPU decode, timed.** Up to 16 steps, each with the host greedy choice.
6. **GPU warm-up, not timed.** One 64-token chunk and one step. This compiles the pipelines.
7. **GPU prefill and decode, timed.** The same work as the CPU's. The clock stops after a readback, not after the enqueue, and each decode step includes the full logits readback, because that is what serving pays.
8. **Release the loser's weights and KV.**

The GPU is timed under the busy scope that every served GPU request holds open, with its extra submissions, readbacks and polling core, so the choice reflects what serving costs.

Tokens are a fixed pattern of valid ids. Prefill and decode are recorded separately.

### Memory while probing

The probe needs the weights and a small KV on each device.

| GPU | What must fit | If it does not |
|---|---|---|
| Discrete | one copy in RAM, one in VRAM | the screens above choose the CPU |
| Integrated | **both copies in system RAM**, plus both KVs and the upload staging | load one after the other |

One after the other means: load the CPU copy, time it, release it, load the GPU copy, time it. If the CPU wins, its weights are loaded again. That costs one more load than the normal probe (**unmeasured**; the file should still be in the OS cache). If even one copy plus its KV does not fit, the model does not load, as today.

### The decision

The cache stores the four rates (prefill and decode, on each device). It does not store the choice. Every load computes the choice from them:

`time(device) = prompt / prefill_rate(device) + output / decode_rate(device)`

- `prompt` and `output` are inputs. They are 1,024 and 256 (**estimated**). Replacing them with the averages of this server's own requests is not built.
- The GPU is chosen when `time(gpu) × 1.15 <= time(cpu)` (**estimated** margin).
- So a different workload, or a different margin in a later version, changes the choice at the next load without a new probe. A running server does not switch, because the loser's weights are gone.
- One device serves both phases, because splitting them would copy the KV across.

An integrated GPU gets no preference and no penalty. It has to win like any other.

### Added startup time

The probe delays the first load of each model, once per cache key.

| Part | Bound |
|---|---|
| Timed prefill and decode | capped at 1.5 s per phase and device, checked between steps. That is at most 6 s plus one step per phase (**estimated**, set by the cap) |
| CPU warm-up | one 64-token chunk and one step: **unmeasured** |
| Pipeline compile in the GPU warm-up | **unmeasured** |
| Uploading the weights to the GPU | one extra pass over the weights: **unmeasured** |

There is no total bound until the three unmeasured rows have numbers. They must be measured on a real GPU before this is on by default. If the total is too long for a first request, the alternative is to serve on the CPU at once and probe when the server is next idle.

### Cache

- **Where:** `~/.builderforce/device-choice.json`, or the file `BFI_DEVICE_CACHE` names. A file that cannot be read or parsed is reported and treated as empty.
- **Key:** adapter name, vendor id, device id, device type, backend, driver and driver version; the model's shape (architecture, layers, widths, weight formats) and KV type; bfi version; CPU name and thread count.
- **Value:** the four rates with the CPU load seen and the date, a failure with its reason and date, or both side by side. Not the choice (see above).

A new probe runs when:

- any part of the key changes, which includes a driver or bfi update;
- the user passes `--reprobe`. `bfi serve --reprobe` forgets each key once, not at every load. It also forgets the marker of the adapter request (section 6);
- the earlier result was not cached, or a failure without rates has expired.

What a failure on the GPU records, decided by its error code and never by its text:

| Failure | Recorded |
|---|---|
| Out of memory, or a lost device | The key uses the CPU for 24 hours. The rates stay beside the failure, so after that the choice returns to them without a new probe. A failure dated in the future counts as expired |
| Two attempts in a row that ended the process | The key uses the CPU until it changes or `--reprobe` is passed |
| Anything else: the GPU did not open in time, a read failed, an error without a code | Nothing. This load uses the CPU and says why |

If other programs use more than 25% of the CPU before or after the CPU's measurement (**estimated** threshold), the result is used for this run and not cached.

**One probe at a time.** Two probes at once would each measure the other's load, so a probe holds an OS file lock beside the cache from before its first load to its end. Another bfi waits for it for up to 60 s, then looks in the cache again. If the lock is still held, that load uses the CPU with the reason "not measured: another bfi is still measuring", and records nothing. The lock covers the processes that share one cache file, which is one user's.

### What the user sees

`bfi ps` shows the device and the reason:

```
NAME          DEVICE                    WHY
qwen3-4b      AMD Radeon Graphics       probe: 1.4x faster than CPU
llama-3-8b    cpu                       the GPU engine does not run llama
```

(Example text, not measurements.)

`/api/ps` and the load log carry the same: the device and the reason, which includes the measured rates where a probe ran. `/health` needs no API key, so it says the `device` and nothing else about the machine.

**Built:** the DEVICE column of `bfi ps` comes from `/api/ps`, the device the loaded engine runs on, and not from `BFI_BACKEND` in the `bfi ps` process.

## 4. Adapter choice

`bfi_core::resident::native_adapter()` reports the adapter as an `AdapterIdentity`: name, kind (discrete, integrated, virtual, software, other), vendor and device id, driver, driver version and backend. **Built** in step 1; on CI's lavapipe it reports a software adapter (**measured**).

wgpu's `HighPerformance` ranks discrete, integrated, other, virtual, then CPU, and takes the first that exists. So it does pick an integrated GPU when that is the only one, and even a software adapter such as lavapipe. That is why the probe checks `is_software()`.

The native backend is Vulkan on Windows and Linux, and Metal on macOS. DX12 is not reachable in the current setup.

## 5. No silent fallback

`BFI_BACKEND` naming an unknown or unavailable backend is an error that lists what is available. **Built**: a load fails with it (`device_from_env()`), and `bfi serve` checks a named backend when it starts and stops there (`check_backend_env()`). Automatic choice logs the device and the reason.

## 6. Failure

| Failure | Behaviour |
|---|---|
| Out of memory at load | Retry with a smaller KV (bfi-engine does this today). Then automatic choice loads on the CPU, says why, and keeps that model off the GPU for 24 hours; an explicit GPU request fails with the reason |
| Out of memory during a request | That request fails with `gpu_out_of_memory` and the slot is reset. Once its buffers are dropped, the pool's free pages go back to the driver, because CubeCL keeps a page whose allocation failed and would hand it out again. Both engines do this through `Qwen3Resident::discard_failed_work`. Later requests continue on the GPU. The reported peak includes that request: the pool is sampled before it is released |
| A finished answer cannot be cached | The answer is still given. bfi-engine says why in `prefixCacheError`; `bfi serve` logs it. Only a lost device fails the turn |
| Another model is asked for | The new name is resolved first; an unknown name drops nothing. A model on the GPU is then dropped before the next one loads, because both may not fit. A model on the CPU is dropped after. If the load fails after a GPU model was dropped, no model is loaded. The next request loads the one it names; one that names none gets the dropped model, loaded again. A model dropped because its file changed or its GPU is gone is not remembered |
| Device lost while serving | Every running request fails with a clear message. With automatic choice the key is marked failed for 24 hours, and the next request loads the CPU model. A GPU asked for by name keeps failing with the reason |
| A driver call that never returns | **Open gap**, see "Open gaps in device loss" |
| Fault inside the driver | It kills the process and no in-process code can catch it. With the marker below, the second in a row makes the next start skip the GPU for that model and say so |

**Why a lost device does not replay the request on the CPU.** The CPU weights were released after the probe, so a replay means reading the whole model again in the middle of a request, then the whole prompt at CPU speed. That time is **unmeasured**; it is at least one full model load. Failing at once is honest, and the client can retry. The first request after the failure waits for the CPU load, and `/api/ps` then gives the loss as the reason for the CPU.

**The marker.** Written just before the probe or a load first touches the GPU, and removed when that work ends, whether it succeeded or returned an error. Only a process that ends in the middle leaves it behind: a crash, but also Ctrl-C, a kill or a power cut.

- It is one file per cache key, so one model that crashes the driver does not turn the GPU off for the others.
- The process holds an OS file lock on it for as long as it lives, and the system releases the lock however the process ends. A locked marker means another bfi is probing or loading; one that can be locked was left behind. A load whose rates are known waits up to 60 s for it, because reading 8 GB at 200 MB/s takes 40 s (**estimated**), and then uses the CPU for that load. The process id in it is for people and is never looked up, so a reused id cannot hide a crash.
- **Two in a row.** One leftover marker may be an interruption, so it is only counted and the GPU is tried again. The second in a row turns that key into a failed entry, with the reason "the last two attempts ended the process". `--reprobe` or a changed key (a new driver, a new bfi) tries again.
- The count is in the marker, written before the GPU work starts, so a real crash loop stops after two, unless every start passes `--reprobe`, which forgets the count. bfi cannot tell a user's `--reprobe` from a supervisor's restart, so the flag is for one start and does not belong in a service's command. Work that ends normally removes the marker and with it the count. A leftover marker that cannot be read counts as one.
- **The adapter request** comes before any key is known, and a driver can crash on it too. It has a marker of its own with the same rule. After two in a row no model asks for an adapter for 24 hours, or until `--reprobe`. Another bfi's request is waited for up to 15 s; the request itself ends after 10 s.
- **Failure first.** An out-of-memory error or a lost device is recorded while the marker is still held, so a bfi that waits for the marker finds the failure and does not load on the full GPU.
- **A driver call that passes its time limit** (the adapter request, 10 s; opening the device, 18 s) is given up on, and the model runs on the CPU with that reason. The call's thread is still in the driver and can still crash the process, so it keeps the marker until the call returns. Nothing waits for it, neither the load nor the end of the process. A process that ends first leaves the marker, which counts as an interrupted attempt. This process does not ask the driver again: every later load, of any model, gets the CPU at once with the same reason. Another bfi sees a live marker.
- **Cleanup.** If the marker cannot be written, it is removed and that load does not try the GPU. A write to the cache also deletes markers older than 30 days that nobody holds and whose key has no entry. It looks at no more than 1,000 files, and only at names of the marker's exact pattern.
- It does not cover a crash later, while serving: the GPU is then tried again at the next start.

**Decided:** no child process for the GPU in the first version. The marker is enough while the GPU is opt-in. Look at this again before step 8 if a real driver crash has been seen.

**Several engines on one device.** wgpu reports an error to the device, not to its cause. Natively each step has the device to itself, first come first served, from its first launch until its errors are read, so an error reaches the engine that caused it. Steps of several engines take turns. What this costs is **unmeasured**.

- The process shares one device, and once lost it stays lost. Going back to the GPU needs a restart until the device handle can be replaced.
- **Memory in `fit`:** it takes one budget and a device label today. It needs a pool: a discrete GPU has its own VRAM budget, while an integrated GPU's weights, KV and staging count against system RAM together with the host's copies. wgpu reports no portable free-VRAM figure, so this remains an estimate, backed by the checked load.

### Open gaps in device loss

A lost device ends every wait with `webgpu_unavailable:`, and a wait that is never answered ends after 10 minutes. These cases are not covered:

- **A driver call that never returns.** The engine thread stays inside it and the request's promise stays pending, because the 10 minutes are only checked between polls. The same holds for the calls that wait for CubeCL's device thread without a limit: `flush`, `sync`, `memory_usage` and the start of `read_async`. Opening is covered: natively it runs on a thread of its own with a limit, and in a browser it ends after about 25 s (`auto` then takes the CPU).
  - A fix needs a watchdog beside the engine thread that answers the request and refuses later ones. The blocked thread, the model and its memory stay until the process exits.
  - **Decided:** not built. Such a call looks the same as a long shader compile, whose length on users' drivers is **unmeasured**, and a false alarm that turns off a working GPU is worse than a rare hang.
- **Lost browser devices add up.** The engines of a page share one device while it lives, and a lost one is destroyed when the next opens, so its GPU memory is free again. CubeCL never removes its server for it, though: one stays per lost device until the page reloads. Its size in the page's memory is **unmeasured**.
- **A loss reported late.** After a panic the engine waits about 3 s for wgpu to report the loss (other errors wait 200 ms). If the report comes later, the panic counts as a bug (`trap`), and the host starts a fresh worker. A real bug is reported 3 s late.

### Open gap in running out of memory

In a browser, a decode step that runs out of memory is still not seen. Only uploads, assembly, KV allocation and KV restore are checked there.

## 7. Packaging

- One feature, `webgpu`, on every OS. **Built**: `cli-release.yml` and `synapse.yml` build `bfi` with it.
- Startup without a model must not open an adapter.

| OS | CPU only | With `webgpu` | Increase |
|---|---|---|---|
| Linux x64 | 5,406,096 B | 12,675,040 B | +7,268,944 B (+134%) |
| Windows x64 | 5,566,464 B | 14,891,008 B | +9,324,544 B (+168%) |
| macOS | **unmeasured** | **unmeasured** | the job was cancelled |

These are **measured** on the bfi-node addon (CI run 51742292945), as a stand-in for the `bfi` binary, which is **unmeasured**.

The resident tests pass on lavapipe in CI, which has timestamp queries. WARP is DX12, so it cannot be used. The macOS runner's Metal has no timestamp queries.

## 8. Output parity

- **Bit-identical:** `get_rows`, and host sampling given the same logits.
- **Close:** everything with floating-point sums. The test tolerances are 1e-3 for matmul, 1e-4 for norm and SwiGLU, 1e-3 (f32 KV) and 5e-3 (f16 KV) for attention, and 1e-4 for a split prefill.
- **Different arithmetic by design:** the CPU's integer kernels multiply a Q8_0 copy of the activations, while the GPU multiplies the f32 activations. On the toy qwen3 that alone moves the prompt logits by a relative 6.89e-3. Against a CPU reference that also uses f32 activations, the GPU differs by 9.6e-7 (f32 KV) and 1.2e-4 (f16 KV). All three are **measured**, in `d6eb236`.
- So greedy text from the CPU and the GPU can differ, and neither is wrong. Falling back in mid-conversation can change the wording of a reply.

Before on-by-default: per-op tolerances for each new kernel; logit error against the f32-activation reference for each architecture and format; top-1 agreement and perplexity change on a fixed text; and one run each on physical AMD, NVIDIA and Intel GPUs.

## Order of work

1. `BFI_BACKEND` errors, adapter identity, a permanent lavapipe job. **Done**.
2. Opaque sequence state with capabilities, CPU only. **Done**. No behaviour change; the existing tests prove it. It puts the state behind a `Box<dyn SeqStore>`, so it needs before and after numbers for decode time per token and for prefix restore time.
3. qwen3 on the GPU through `Engine`, opt-in with `BFI_BACKEND`. **Done**. It also runs Q4_K and Q6_K, whose GPU kernels landed first.
4. Readback timing on real GPUs; then the device sampler if it pays.
5. Q4_K_M and llama. Open: llama, and Q5_K.
6. Probe, cache, fallback and `bfi ps`. **Done**, opt-in with `BFI_BACKEND=fastest`. Its time on one integrated GPU is in [First physical GPU](#first-physical-gpu).
7. bfi-node moves from bfi-engine to `Engine`.
8. On by default. Before it: the parity runs of section 8 on physical GPUs, a total bound for the probe, and another look at the child process.
9. The remaining architectures and formats.

| Crate | Work | Lines (**estimated**) | Risk |
|---|---|---|---|
| bfi-core | adapter identity, backend errors, replaceable device | 400 | medium |
| bfi-core | missing weight and KV formats, new ops, device sampler | 1,600 | high |
| bfi-models | opaque state, resident decoder from `Family` data, `forward_each`, embeddings | 1,200 | high |
| bfi-prefix | snapshots through the state, VRAM budget | 400 | medium |
| bfi-runtime | feature report, probe and cache, `fit` pools, fallback | 800 | medium |
| bfi-engine | read `StateCaps` instead of matching on the device | 200 | low |
| bfi-server, bfi | flags, health, metrics, `ps`, packaging | 400 | low |

## Retire afterwards

These wait for the user's decision and no step above removes them: the cuda and rocm features, the per-op `GpuBackend` (it reads every result back to the host, but it is the only GPU path for PQ2_0 and PTQ1_0), and bfi-engine's `Runner`.

## First physical GPU

Windows 11, Ryzen 7 7735HS with integrated Radeon graphics (driver 32.0.21045.35002), Qwen3 0.6B Q4_K_M, built from `66283e4` by CI run 52731192146. All **measured**, one run each, so they show the size of the gap and not its exact value.

| | CPU | GPU (Vulkan) |
|---|---|---|
| Decode, 256 tokens | 29.9 tokens/s | 8.5 tokens/s |
| First token, 13-token prompt | 72 ms | 2,313 ms |
| Load | 359 ms | 2,983 ms |
| Peak GPU memory | | 2.56 GB |

- `BFI_BACKEND=fastest` measured 174.1 prompt and 28.4 generated tokens/s on the CPU against 6.4 and 7.8 on the GPU, and chose the CPU.
- That first load took 30.1 s with the probe. The second took 0.5 s from the cache.
- `bfi serve` with `BFI_BACKEND=gpu` answered a 22-token prompt after 3.6 s, and the same prompt again after 99 ms from the prefix cache.
- The GPU's text was sensible and differed from the CPU's, as section 8 expects.

## Not yet known

- GPU against CPU speed on a discrete GPU, on Metal and on Intel.
- Readback, pipeline compile and weight upload times.
- Busy-time metering on a physical GPU.
