# qwen35 (Qwen3.5, Bonsai) spec pin

The architecture is what llama.cpp runs: tag `b13628`, `src/models/qwen35.cpp`, with ggml's
`ggml_ssm_conv` and `ggml_gated_delta_net`. bfi's kernels and layers follow those files
(THIRD_PARTY_NOTICES).

## Layer kinds

`block_count` includes the `nextn_predict_layers` MTP blocks at its end. The blocks before them
are the trunk. A trunk layer's kind comes from the first of these that names it
(`src/layer_kinds.rs`):

1. `qwen35.attention.recurrent_layers`: a bool per block, true = gated delta.
2. `qwen35.attention.layer_types` (bfi only): `linear_attention` / `recurrent` / `gated_delta` /
   `delta_net` / `ssm`, or a nonzero integer, = gated delta; `full_attention` / `attention` /
   `full` / `mha`, or 0, = full attention.
3. `qwen35.full_attention_interval` = n, 4 when absent: layer `il` is full iff `(il + 1) % n == 0`.

## Layer

`x += attn(rms_norm(x, attn_norm))`, then `x += swiglu_ffn(rms_norm(x, post_attention_norm))`.

**Full attention** (`full.rs`). `attn_q` has `2 × head_dim` rows a head: the query, then a gate.
Q and K RMS norm per head, RoPE, softmax attention, then each head's output times
`sigmoid(gate)`, then `attn_output`.

**RoPE** turns the first `rope.dimension_count` dims, pair `(i, i + n_rot / 2)`. llama.cpp picks
one of four positions per pair (interleaved M-RoPE). For text the first three are equal, so this
is qwen3's RoPE. Sections that give a pair to the fourth position are refused. A linear or YaRN
`rope.scaling` is applied as for every architecture (`src/rope_scaling.rs`).

**Hadamard-folded weights** (`src/hadamard.rs`, keys `prism.hadamard.*`; the published Bonsai 2
and 2.5 files have them). A listed weight is stored as `W·D·H`: signs `D`, then the normalized Walsh-Hadamard
transform `H` of each `block_size` inputs. Its input is signed and transformed first; projections
of one input share the result, and `ssm_beta` / `ssm_alpha` keep the plain one. A folded
`token_embd` row is transformed, then signed, after the lookup, and with `tied_output` the head
reads it as a folded weight. `gdn_v_grouped` puts the V heads of each K head side by side in
`ssm_out`'s input. A LoRA delta is folded like the weight it is merged into. An architecture that
does not apply this refuses the file. The untied version-1 files (9B, 27B, 2.5-27B) have not been
run on real weights yet.

**Refused at load**: biases other than `ssm_dt.bias`, a conv kernel that is not a matrix, a
`rope.dimension_count` wider than a head, another `rope.scaling` type or key, over 512 blocks or none to run, and delta layers that
would keep over 2^24 values each.

**Gated delta** (`delta.rs`). Its heads come from `ssm.group_count` (Q/K), `ssm.time_step_rank`
(V) and `ssm.state_size` (width), not from `attention.*`.

| Step | Tensors |
|---|---|
| project `[q, k, v]` and `z` | `attn_qkv` + `attn_gate`, or fused `attn_qkv_gate` |
| project `beta` and `alpha` | `ssm_beta` + `ssm_alpha`, or fused `ssm_beta_alpha` |
| `g = softplus(alpha + dt) · a` | `ssm_dt.bias`, `ssm_a` (no `.weight`; already negative) |
| causal depthwise conv over `[q, k, v]`, then SiLU | `ssm_conv1d` (entry 0 = oldest token) |
| L2 norm of q and k per head | |
| `M *= exp(g)`; `M += (v - M·k) · sigmoid(beta) ⊗ k`; `y = M·q / √d` | state `[v_heads, d, d]` |
| `rms_norm(y) ⊙ silu(z)`, then the output projection | `ssm_norm`, `ssm_out` |

The conv is causal over the whole sequence, not over one call: a delta layer keeps the conv's
last `kernel - 1` input rows with its recurrent state (`SeqState::conv_history`), and a call
computes its own rows behind them, so decode equals prefill however the prompt is cut.

MTP / next-n tensors (`mtp.*`, `nextn.*`, `blk.{i}` past the trunk) are **loaded and not run**.
