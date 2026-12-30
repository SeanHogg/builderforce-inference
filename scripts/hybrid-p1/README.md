# CPU controls for the native Mamba change

This measurement branch leaves engine production code untouched. The workflow in [hybrid-p1.yml](../../.github/workflows/hybrid-p1.yml) checks out the tested revisions separately. It grants read access only. The model files stay on the runners.

## Replay

1. Review the two engine SHAs and the measurement scripts. Keep the workflow commit and the artifacts for each pass. The workflow starts on pushes with measurement changes to `bench/hybrid-p1-before` or `bench/hybrid-p1-after`.
2. Before native Mamba, pin `BASE` to the completed P0 revision and leave `CANDIDATE` empty. Run the before branch. Retain the manifest, sample rows and parity reports.
3. For the after branch, start from the same measurement commit and keep the controls and checkpoint hashes frozen and set `CANDIDATE` to the reviewed full SHA. Each runner rebuilds both revisions and alternates order. Use within-job comparisons for speed claims. Never compare timings collected on separate machines as a matched pair.
4. Download the matching `hybrid-p1-x64`, `hybrid-p1-arm64` and `hybrid-p1-parity` artifacts. Verify each archive SHA-256 against its GitHub Actions digest. Check source, binary fingerprints and model pins in the manifest. Compare replay and task hashes with the first pass before interpreting any results.

The model cards identify the following public files as Apache-2.0. The download step verifies the revision, byte count and SHA-256. [fixtures.mjs](fixtures.mjs) binds the controls to the repository’s existing model pins.

| Model | Role |
| --- | --- |
| [Qwen3.5 0.8B Q8_0](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) | Hybrid recurrent and attention control |
| [SmolLM2 135M Instruct Q8_0](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | Dense Llama-family control |
| [Mamba 130M F16](https://huggingface.co/mradermacher/Mamba-130M-GGUF/tree/499448714df0a20b054780e9f3f86766810a7df7) | Separate Mamba-1 CLI measurement and greedy parity on the candidate only, from [Q-bert](https://huggingface.co/Q-bert/Mamba-130M) |

## Measurements and checks

- The Linux CPU jobs use seven alternating rounds. Samples with measured background load above 25% are retried up to three attempts. Very short processes may finish before the first in-process load sample. Check each row’s load history. Require complete groups and strictly disjoint ranges before calling a difference.
- A fresh CLI process reads a short or approximately 2,048-token synthetic prompt. The CLI reports actual count, load, peak resident set, retained bytes and greedy decode on a separate short input. A separate 64-step fixed-token decode starts from an empty cache. Report short generation honestly.
- Each fresh Node process loads a CPU addon and streams identical short or approximately 2,000-token chat requests. It submits the initial turn, a verbatim replay and a follow-up with a fixed assistant message. Repeat with prefix cache disabled and with a 1 GiB budget. Inspect measured cached tokens on each request, especially at recurrent boundaries. A process peak includes the full session. The OS file cache is uncontrolled.
- Compare request hashes, complete generated-text hashes, token counts and finish reasons on the same prompts. First text measures the first nonblank content including reasoning text. The total generation rate here includes prompt processing.
- In a separate process, [quality.mjs](quality.mjs) stores three public prompts, raw responses, tags and exact scores in `quality.json`. Only outer whitespace is ignored. Three prompts can expose regressions but cannot establish general model quality.
- The x64 parity job uses pinned llama.cpp b13628 and raw greedy token choices on prose, code and multilingual inputs. Quantized controls follow the existing architecture parity procedure with float references. Mamba F16 is already floating point. [mamba.mjs](mamba.mjs) requires exact tokenization and all 32 generated IDs per prompt. It records teacher-forced log-probability errors against the same GGUF in `mamba.json`. No chat template is assumed for Mamba.

After timing unmodified engine binaries, the workflow verifies the original tests file against the prefix of the test fixture at `81f6764`. It replaces only `crates/bfi-models/src/mamba/tests.rs` in the disposable candidate checkout to append a single integration test. Both CPU jobs check Mamba unit coverage and exercise split versus batch behavior with the same real F16 file. The second pass also publishes separate `mamba-f16-x64` and `mamba-f16-arm64` artifacts for the native CLI. These cover seven fresh runs per length and seven independent 64-step fixed-token measurements on the same Mamba F16 file. The first token refers to the separate short input used for greedy decode. No speedup applies against the unsupported baseline or a different model.

Use `node --test scripts/hybrid-p1/check.test.mjs` to verify the fixed checkpoints, scorer and report safeguards without weights or a native build.
