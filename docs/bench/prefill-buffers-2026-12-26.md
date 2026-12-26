# CPU prompt buffers (AI-15, 2026-12-26)

Keep the smaller per-task buffers and reuse the zeroed hidden-row storage across layers.
Leave out the 512-token cap. Reuse cleared the speed threshold on two CPU models, at a
cost of 25–26 MiB in median peak RSS on Qwen3-4B at `--pp 2048`.

## How the decision was made

[Run 51912523837](https://github.com/SeanHogg/builderforce-inference/actions/runs/51912523837)
compared four historical builds. The baseline was `6205b6c`. Buffers alone (`3dcd7a9`)
sized the second products of a fused call to one task. Two alternatives each started
from that change. Reuse (`ae4cade`) cleared and reused the hidden rows. The cap
(`049f600`) split the prompt into passes of at most 512 tokens.

The main comparison (`AB ALL`) had six jobs, two Qwen3 Q4_K_M models and three
requested prompt lengths (512, 1024, 2048). Each of the 36 combinations had seven
interleaved rounds per build, 1,008 samples in all. Separate single-thread, fault and
long-prompt probes are excluded. The lengths are `bfi bench --pp` arguments. Tokenization
can add a trailing token. Compare ranges within each job using the printed precision.
Touching ranges count as overlapping.

The cap had to lower peak memory at 2048 and lose to buffers alone with separate
ranges in at most one combination. It lowered peak memory on both models in all
six jobs and won eight speed comparisons, but lost three. All three losses were on
1.7B at 1024. The fallback rule called for considering reuse if its minimum speed
exceeded the maximum for buffers alone at 1024 or 2048 on at least two machines.
Reuse won four comparisons across two machines and lost none with separate ranges.
The other 32 comparisons overlapped.

## Measurements

Prompt tokens per second, median (minimum–maximum). These are all four qualifying
reuse wins and all three cap losses. The job number identifies the runner even when
several jobs reported the same CPU model.

| Job | CPU | Threads | Model | --pp | Buffers alone | Reuse | Cap |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| ab-3 | EPYC 9V74 | 2 | 1.7B | 2048 | 119.8 (119.6–119.9) | 122.2 (122.0–122.4) | 119.6 (119.1–120.0) |
| ab-2 | Neoverse N2 | 4 | 1.7B | 2048 | 126.5 (126.1–127.0) | 128.3 (127.7–128.8) | 127.2 (123.1–127.5) |
| ab-3 | EPYC 9V74 | 2 | 4B | 1024 | 55.1 (54.7–55.5) | 57.1 (56.9–57.3) | 57.0 (56.9–57.1) |
| ab-3 | EPYC 9V74 | 2 | 4B | 2048 | 45.1 (45.1–45.3) | 46.0 (45.9–46.1) | 47.0 (46.9–47.1) |
| ab-5 | EPYC 9V74 | 2 | 1.7B | 1024 | 143.7 (142.6–144.3) | 142.7 (141.9–144.1) | 139.0 (137.9–139.9) |
| ab-3 | EPYC 9V74 | 2 | 1.7B | 1024 | 146.8 (146.4–147.1) | 146.3 (146.0–146.4) | 141.3 (140.9–141.9) |
| ab-2 | Neoverse N2 | 4 | 1.7B | 1024 | 163.3 (161.2–165.6) | 163.8 (159.9–164.9) | 158.6 (153.9–159.4) |

Peak RSS at `--pp 2048` on the two qualifying runners, median (minimum–maximum).
The [harness](../../bench/prefill-lengths.mjs) divides KiB by 1024, so units are MiB.

| Job | Model | Buffers alone | Reuse | Cap |
| --- | --- | ---: | ---: | ---: |
| ab-3 | 1.7B | 1725 (1725–1725) | 1725 (1725–1725) | 1606 (1606–1606) |
| ab-2 | 1.7B | 1726 (1726–1727) | 1726 (1726–1727) | 1608 (1607–1608) |
| ab-3 | 4B | 3258 (3258–3258) | 3284 (3284–3284) | 3090 (3090–3090) |
| ab-2 | 4B | 3259 (3259–3260) | 3285 (3285–3285) | 3092 (3092–3092) |

The integrated implementation restricts reuse to fused CPU SwiGLU results
(`6662440`). The measurements above predate that restriction and the
[AMX integration](amx-prefill-rule.md). For the earlier kernel measurements,
see [CPU prefill kernels](cpu-prefill-kernels-2026-12-25.md).
