# bfi CLI 2026.12.26

This release includes the standalone CPU CLI, the bf-context local code search service and Teach-once helpers for Windows and macOS. The binaries are unsigned. Verify each download against SHA256SUMS. For Synapse, the desktop app, use the latest v-series release.

## Chat template behaviour change

A template can refuse a conversation. If the original render succeeds, bfi keeps its exact output. When the template explicitly raises an exception, bfi retries once within the same resource limits. It combines neighbouring turns and labels system and tool text, including tool call names and arguments. On a successful retry, the answer includes `"prompt_folded": true` alongside usage. For streams, read the final OpenAI JSON chunk before `[DONE]`, the Anthropic `message_delta`, or the JSON line with `"done": true`.

If the template refuses again, `bfi serve` returns HTTP 400 with `prompt_refused` and the first reason. Clients should change the conversation before retrying. A template can also silently omit tools. In [the three conversation probes](https://github.com/SeanHogg/builderforce-inference/actions/runs/51971038960), the tested Llama, Llama SentencePiece, Gemma 3 and Phi-3 templates omitted the offered tools. The TinyMistral base file had no template. Qwen3, Qwen3.5 and both Bonsai 2 templates rendered them.

## Rebuild Bonsai indexes

Bonsai 4B and every other model using the general embedding recipe move from `r2` to
`r4` on native hosts and `r4-web` in the browser. Qwen3-Embedding 0.6B keeps `r3` and
`r3-web`. Its existing indexes with the correct host revision need no migration.

Update the host's accepted revisions together with the engine. Re-embed the original
texts into a separate index for each model, host and revision. While rebuilding, use
keyword search or keep the old engine paired with its old index. Switch queries and
stored vectors together. Never relabel `r2` vectors or copy them into the new index.

Keep separate native indexes for `bfi-node` and `bf-context` or `bfi serve`.
For Bonsai, the addon caps input at 1,024 tokens while the other native hosts use
the model context limit. Longer texts can produce different vectors even at `r4`.

In the [28-text Bonsai comparison](https://github.com/SeanHogg/builderforce-inference/actions/runs/51986434660)
against `6205b6c`, the minimum cosine was 0.99990944 on x64 and 0.99985919 on ARM64
(Neoverse N2, “mark after a token”). Reusing `r2` required at least 0.9999 on both.

## Local model support

The CPU engine accepts compatible LoRA adapters for Qwen3, Qwen3.5, Llama, Gemma 3 and Phi-3. A rejected adapter produces HTTP 422. For code search, Qwen3-Embedding 0.6B requires Q8_0 weights and uses a 1,024-token limit including the end token. Native revision `r3` and browser revision `r3-web` need separate indexes. The app controls when to switch its default.
