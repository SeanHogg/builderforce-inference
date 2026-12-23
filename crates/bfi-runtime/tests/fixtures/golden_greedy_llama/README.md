# llama.cpp greedy reference ids for `golden_greedy.rs`

`NN.ids` (one token id per line) is llama.cpp's greedy continuation of prompt `NN` of
`golden_greedy.rs`'s 20-prompt corpus, 48 tokens each.

- Model: `Qwen3-0.6B-Q4_K_M.gguf` from `unsloth/Qwen3-0.6B-GGUF`,
  SHA-256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
- Engine: llama.cpp b13628 (`1415ad311`), `llama-server -m <gguf> -t 8 -c 2048 -np 1 --port 18931`.
- Request per prompt: `POST /completion` with `temperature 0`, `top_k 1`, `n_predict 48`,
  `cache_prompt false`, `return_tokens true` (`capture.mjs <out-dir>`).

The test compares bfi's greedy ids against these and asserts a regression floor, not
parity: llama.cpp and bfi differ in numerics, so near-tie tokens diverge (see
`docs/bench/cpu-prefill-2026-12-22.md`).
