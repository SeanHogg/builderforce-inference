# builderforce-inference

> Part of [Builderforce open source](https://builderforce.ai/open-source): the MIT projects Builderforce.ai is built on.

The Builderforce native inference engine (`bfi`) and local code-context service (`bf-context`). Run local models and give the Builderforce extension fast code search, repo maps, and prompt compression. The engine status and Ollama import details are in the [native engine specification](docs/PRD-native-engine.md).

## Synapse desktop app

The Synapse replacement uses a Code-OSS build recipe in [`app/`](app/). It packages the Builderforce and Spawn VS Code extensions. The [build and release instructions](app/README.md) cover the desktop package.

- Local models run with `bfi serve`, which the Builderforce extension discovers through `~/.builderforce/bfi.json`. The extension can also run models in-process through `@seanhogg/bfi-node`.
- The extension discovers the loopback code-context service through `~/.builderforce/desktop.json`, written by `bf-context serve`.

## Install

### Synapse, the desktop app (recommended)

Download Synapse for Windows, macOS (Apple silicon or Intel) or Linux (.deb) from the
[latest release](https://github.com/SeanHogg/builderforce-inference/releases/latest), or from
[builderforce.ai](https://builderforce.ai). Synapse is Builderforce in one desktop app, with local models
built in: every installer carries the `bfi` engine, so there is nothing else to install.

### The `bfi` CLI on its own

For a headless machine, a server, or your own tools. Each CLI release is tagged `bfi-v<version>` on the
[releases page](https://github.com/SeanHogg/builderforce-inference/releases) and carries one binary per
platform plus `SHA256SUMS`:

| Platform | Asset |
|---|---|
| Windows x64 | `bfi-x86_64-pc-windows-msvc.exe` |
| macOS Apple silicon | `bfi-aarch64-apple-darwin` |
| macOS Intel | `bfi-x86_64-apple-darwin` |
| Linux x64 | `bfi-x86_64-unknown-linux-gnu` |

```sh
# Check the download, then put it on your PATH as `bfi`.
sha256sum --ignore-missing -c SHA256SUMS       # macOS: shasum -a 256 --ignore-missing -c SHA256SUMS
chmod +x bfi-x86_64-unknown-linux-gnu && mv bfi-x86_64-unknown-linux-gnu ~/.local/bin/bfi
```

The release binaries are CPU builds and are not code-signed yet, so macOS Gatekeeper and Windows
SmartScreen ask before the first run. Or build from source (Rust stable):

```sh
cargo install --git https://github.com/SeanHogg/builderforce-inference bfi
```

### Quick start

```sh
bfi fit prism-ml/Bonsai-8B-gguf:Q1_0    # will it fit this machine? Reads only the GGUF header
bfi pull prism-ml/Bonsai-8B-gguf:Q1_0   # resumable download, sha256-verified
bfi serve                               # prints the address it bound
```

`bfi serve` asks for port 11434 and takes the next free port when that one is taken (for example by
Ollama). The port it actually bound is printed and written to `~/.builderforce/bfi.json`
(`{port, pid, version, token}`); tools should read it from there rather than assume 11434.
`bfi ls` lists installed models; `GET /v1/models` names them as the API expects.

### Point your tools at it

| Client style | Base URL |
|---|---|
| OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) | `http://127.0.0.1:<port>/v1` |
| Anthropic (`/v1/messages`) | `http://127.0.0.1:<port>/v1` |
| Ollama (`/api/chat`, `/api/generate`, `/api/tags`, ...) | `http://127.0.0.1:<port>` |

`bfi serve` listens on loopback only. With `--auth`, every route but `/health` needs a key, sent as
`Authorization: Bearer <key>` or `x-api-key: <key>`: set `BFI_API_KEY` to choose it, or `bfi serve --auth`
prints a generated one (it is also the `token` in `bfi.json`).

## Layout

| Path | What |
|---|---|
| `crates/bfi-gguf` | GGUF v2/v3 reader and GGML type registry (including PrismML `PQ2_0` / `PTQ1_0`) |
| `crates/bfi-core` | Tensor + Backend trait; CPU reference kernels |
| `crates/bfi-models` | Architecture registry (`qwen3` first, then `qwen35`) |
| `crates/bfi-runtime` | Tokenizer, sampler, `mix_decode` concurrent token mixing and `generate_batch`, prefix cache, grammar-constrained decode, embeddings, model store, `bfi fit` |
| `crates/bfi-server` | OpenAI / Anthropic / Ollama HTTP API |
| `crates/bfi` | CLI: `pull`, `run`, `serve`, `fit`, `ls`, `rm`, `ps`, `bench` |
| `crates/bf-context` | Loopback context service used by Synapse and the Builderforce VS Code extension |
| `crates/bf-teach` | `bf-teach-helper`: records a program's UI actions and replays them, over JSON lines on stdin/stdout (Windows and macOS) |
| `crates/bf-home` | The per-user `~/.builderforce` directory (paths with env overrides, user-only discovery-file writes) shared by bf-context, bfi-server and the model store |
| `crates/bf-index` | Code index (tree-sitter, BM25, local embeddings, reference-ranked repo map) |
| `crates/bf-compress` | LLMLingua-2 token-level prompt compression; code fences, paths and numbers are never touched (ONNX model behind the `compress` feature) |

## Build

```sh
cargo build --workspace
```

The default build has no ONNX Runtime and downloads no model. LLMLingua-2 compression is opt-in:

```sh
cargo build -p bf-context --features compress
```

### `bfi` engine options

`bfi run`, `bfi serve` and `bfi bench` take the same engine flags. `bfi serve` also reads them from the environment, so a supervisor or service manager can set them:

| Flag | Env (`bfi serve`) | What |
|---|---|---|
| `--spec-lookup` | `BFI_SPEC_LOOKUP=1\|true\|on` (`0\|false\|off` turns it off) | Prompt-lookup speculative decoding: draft tokens from n-gram matches in the context and verify them in one forward pass. Off by default. `bfi bench --spec-lookup` also times it against plain decode and reports the acceptance rate. |
| `--draft-len N` | | Tokens drafted per verify pass with `--spec-lookup` (default 4). |
| `--prefix-cache-mb N` | `BFI_PREFIX_CACHE_MB=N` | Prefix-cache budget in MiB: the cached K/V of earlier prompts, reused when a request shares their prefix (default 1024). |

### `bf-context` commands

Use **BuilderForce Workspace** in the Builderforce extension for MCP. Migrate legacy `synapse mcp` and `bf-context mcp` registrations to that server. The extension can use the loopback context service for hybrid search and compression when available.

```sh
bf-context serve                         # run the loopback service the Builderforce extension discovers
bf-context index <dir>                   # index a workspace once and print its status
bf-context search <dir> <query>          # search a workspace and print the hits as JSON
bf-context repo-map --root <dir> [--max-tokens N] [--focus <path>…] [--query <task>…]
                                         # print the reference-ranked repo map
bf-context compress [--rate R] < file    # LLMLingua-2 compress stdin to stdout (`compress` feature)
```

`repo-map` ranks files by how much the rest of the code depends on them (PageRank over the reference graph) and lists each file's most-referenced definitions with their signature lines, within the token budget (default 1500, max 8000). `--focus` paths and the files, file names and symbols named in `--query` personalize the ranking: they rank first and their neighbourhood next. The same options are on `POST /v1/repo-map` (`maxTokens`, `focus`, `query`).

`compress` keeps the share `R` of prose tokens (default 0.5) that the LLMLingua-2 classifier marks as load-bearing, in their original order; fenced code, paths, URLs, inline code and numbers are copied verbatim. Token counts go to stderr, so the output pipes cleanly. The same operation is `POST /v1/compress`, available with `--features compress`.

The code index parses Rust, TypeScript, JavaScript, Python, Go, Java, C# (`.cs`), Ruby (`.rb`), PHP (`.php`), Kotlin (`.kt`, `.kts`) and Swift (`.swift`) with tree-sitter.

### Golden dequant (PRD §8 M2)

CI `cargo test -p bfi-gguf` does **not** need weights. To sample 8 real blocks of each M2 type (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `PQ2_0`, `PTQ1_0`) from a Bonsai / qwen3 GGUF:

```sh
BFI_GOLDEN_GGUF=/path/to/model.gguf cargo test -p bfi-gguf --test golden_dequant -- --ignored --nocapture
```

To compare against llama.cpp C-reference dumps (`<TYPE>-<i>.f32`, little-endian f32, one block each), set `BFI_GOLDEN_REF=/path/to/dumps`. Bit-exact by default; `BFI_GOLDEN_ULP=1` allows ≤1 ULP.

Tokenizer (2,000-line mixed corpus) and greedy 20-prompt identity vs llama.cpp:

```sh
BFI_GOLDEN_GGUF=/path/to/qwen3.gguf cargo test -p bfi-runtime --test golden_tokenize -- --ignored --nocapture
BFI_GOLDEN_GGUF=/path/to/qwen3-0.6b.gguf cargo test -p bfi-runtime --test golden_greedy -- --ignored --nocapture
```

Optional: `BFI_LLAMA_TOKENIZE` (llama-tokenize binary), `BFI_LLAMA_IDS` / `BFI_LLAMA_LOGITS` dump dirs.

History was extracted from `SeanHogg/Builderforce.ai` (`desktop/`).

## License

MIT
