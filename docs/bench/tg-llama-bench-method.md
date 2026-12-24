# tg, two ways: `tg128` and `tg128 (llama-bench method)`

`bfi bench --pp 512 --tg 128` prints two tg rows. Neither replaces the other, and
`bench/engines-bench.mjs` reports both (`results.md`, `results.json`).

| row | metric in engines-bench | what it times |
|---|---|---|
| `tg128` | `tg128` | bfi's engine path: generated tokens / seconds from the first token chosen to the last token's forward. The window holds N-1 greedy picks over the vocab (about 0.8 ms/token on the arm64 CI runner with a 151936-entry vocab, about 6% of a 14 ms token) and decoding starts a few prompt tokens deep in the KV cache. |
| `tg128 (llama-bench method)` | `tg128_lb` | N one-token forwards from an empty KV cache, one fixed token, no sampling. |

## How llama-bench times tg (from the llama.cpp source, described, not copied)

llama-bench's tg test clears the context's memory (the KV cache), so decoding starts at
position 0. It then runs `n_gen` iterations. Each is one `llama_decode` of a batch holding a
single token, followed by a synchronize. The token is the same every iteration: the BOS token
when the model adds one, otherwise a random vocabulary id. Nothing is sampled, so no
logits-to-token step runs in the loop, and nothing is detokenized. The clock covers the whole
loop, and the rate is `n_gen / seconds`. (The logits of each decode are still computed, as in
any decode.)

## What bfi does for the `(llama-bench method)` row

`Engine::time_forward_only(n)` (`crates/bfi-runtime/src/engine/forward_only.rs`) allocates a
fresh sequence state (an empty cache), then calls `Model::forward` with one token, the
tokenizer's BOS (id 0 when it has none), at the next position, `n` times. The clock covers the
loop. It calls the same `Model::forward` the generate loop uses. It has no prefill, prefix
cache, sampling, constraint masking or detokenize. It is a timing seam over the existing model
call, not a second decode path.

## Reading the verdicts

- `tg128_lb` (like-for-like: llama-bench method): bfi's `tg128 (llama-bench method)` against
  llama.cpp / ik_llama.cpp `tg128`. Use this for an engine-vs-engine tg claim.
- `tg128` (bfi engine path incl. sampling): the existing reading, kept. It is what a user of
  `bfi run` / `bfi serve` sees. Against llama-bench's tg128 it is not like-for-like.
- A pair where neither side has a `tg128_lb` sample (llama-bench against llama-bench, or older
  bfi builds) gets no `tg128_lb` verdict.
