# CPU model loading and memory, 27 December 2026

[Five alternating pairs per file](https://github.com/SeanHogg/builderforce-inference/actions/runs/52070007346/job/161002428594) on Linux x64, AMD EPYC 9V45, two CPU threads. The baseline is 4000498. The candidate is d6183ba with only the experiment harness added at 1f0a0c8. Both release builds used the same runner and the same pinned, digest-checked files.

Each cell shows minimum / median / maximum. Load time starts before opening the file and ends when the native addon completes the load. It excludes download, verification, engine creation and inference. Each trial used a fresh Node 24 process and 4 MiB reads with one chunk queued. The OS file cache was not flushed. Peak RSS is the process high-water mark through loading. The final columns are separate RSS readings just after loading. Each memory reading is in MiB.

| File | Baseline ms | Candidate ms | Baseline peak | Candidate peak | Baseline RSS | Candidate RSS |
|---|---|---|---|---|---|---|
| Bonsai-1.7B-Q1_0.gguf | 285.5 / 293.0 / 314.9 | 215.1 / 230.1 / 233.7 | 452.5 / 469.5 / 481.4 | 408.4 / 423.3 / 431.2 | 438.0 / 469.5 / 481.4 | 408.4 / 423.5 / 431.3 |
| Qwen3-0.6B-Q8_0.gguf | 483.0 / 524.1 / 575.8 | 369.2 / 411.1 / 465.4 | 868.0 / 875.9 / 877.9 | 799.4 / 807.4 / 837.0 | 868.0 / 875.9 / 877.9 | 799.4 / 807.4 / 837.0 |
| Qwen3-Embedding-0.6B-Q8_0.gguf | 522.0 / 528.9 / 555.4 | 363.8 / 388.3 / 389.4 | 854.3 / 874.1 / 882.6 | 792.9 / 801.2 / 817.0 | 835.0 / 870.6 / 882.6 | 793.0 / 801.2 / 817.0 |

Load time and peak RSS ranges separated on all three files. Median load time fell by 21.5% for Bonsai, 21.6% for Qwen chat and 26.6% for Qwen search. Median peak RSS fell by 46.2, 68.5 and 72.9 MiB respectively. These results cover the CPU stream loader. They do not measure app startup or generation speed.

After measurement, the experiment hashed the response choices from a greedy chat request capped at 12 tokens, or a finite, nonzero 1,024-element vector from the embedding model. All ten hashes for each file agreed. [Separate x64 and ARM64 checks](https://github.com/SeanHogg/builderforce-inference/actions/runs/52070007403) covered tensor ownership, truncation, tokenizer behavior and simulated out-of-memory cases.

## Work removed

- CPU loading can retain the stream's exact-size packed matrix allocation. It still checks the layout, converts selected matrices to interleaved storage and copies borrowed or oversized buffers as needed.
- Token IDs and reverse lookup share token text. The tokenizer borrows merge inputs and stores single splits inline. Alternative splits keep the earliest rank for each boundary.
- The engine releases parsed metadata after initializing the tokenizer and backend. Later chunks use the tensor index. Other stream consumers keep the metadata unless they opt in.

An [earlier comparison](https://github.com/SeanHogg/builderforce-inference/actions/runs/52069553363/job/161000981608) measured the first two changes on a different processor. It cannot isolate the contribution of the third change. The measurements above apply to the combined changes.
