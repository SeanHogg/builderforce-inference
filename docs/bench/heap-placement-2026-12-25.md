# A decode benchmark can move 7% without a code change (2026-12-25)

The decode time of a very small model depends on where its KV cache lies on the heap, and on some CPUs on the process
it runs in. For such a model, a change below about 15% at one heap layout and in few processes is not evidence of a gain
or a loss. A real model (Qwen3-0.6B) moved by at most 1.0% over seven placements of its KV cache, on the one CPU model
where that was measured.

The question behind these runs: did the opaque sequence state (step 2 of `docs/design/gpu-by-default.md`) slow decode?
"Before" and "after" are the source without and with it (built from `e164f25`). Both allocate the same buffers.

## The run that says yes

Run 51778039385: one VM (Intel Xeon 6975P-C), 9 alternating pairs, the toy model, a test build without link-time
optimisation, one heap layout. µs per token, median (range).

| Model | Tokens held | Before | After | Change | Ranges |
|---|---|---|---|---|---|
| qwen3 28 layers | 8 | 121.5 (115.9–123.8) | 118.1 (115.2–119.9) | −2.8% | overlap |
| qwen3 28 layers | 32 | 138.1 (135.5–143.7) | 137.1 (135.7–139.0) | −0.8% | overlap |
| qwen3 28 layers | 48 | 153.1 (147.8–157.2) | 148.9 (147.3–150.6) | −2.8% | overlap |
| qwen3 28 layers | 64 | 163.5 (158.7–168.9) | 161.2 (159.7–161.9) | −1.4% | overlap |
| qwen3 28 layers | 80 | 177.0 (172.2–182.6) | 174.4 (173.0–175.9) | −1.5% | overlap |
| qwen3 28 layers | 96 | 186.7 (181.7–190.1) | 191.4 (189.8–194.5) | +2.5% | overlap |
| qwen3 28 layers | 128 | 213.9 (210.2–222.5) | 225.7 (221.2–228.0) | +5.5% | overlap |
| qwen3 28 layers | 256 | 342.7 (340.4–347.4) | 367.5 (364.1–371.9) | +7.2% | slower |
| qwen3 28 layers | 512 | 635.9 (625.7–654.4) | 657.7 (648.3–673.6) | +3.4% | overlap |
| qwen35 2 layers | 1 | 10.6 (9.7–10.9) | 9.8 (9.7–10.0) | −7.2% | overlap |
| qwen35 2 layers | 3 | 10.8 (10.3–11.0) | 10.3 (9.9–10.4) | −5.1% | overlap |
| qwen35 2 layers | 7 | 11.0 (10.6–11.4) | 10.4 (10.1–10.7) | −5.5% | overlap |

At 256 tokens every "after" is slower than every "before". This is **not explained**. The toy was not measured again on
that CPU model. Qwen3-0.6B was, and it shows no slowdown there: see the 6975P-C below.

## Heap padding, AMD EPYC 9V74

Run: 51779764904, one VM (AMD EPYC 9V74), CPU backend, every build in the same job. Model: the toy qwen3 of the tests
(28 layers, 8 values wide), which measures the engine's overhead and memory access more than its kernels. A real
model is timed below, but its KV cache hardly moved.

- Before: `f17f895`. After: the opaque sequence state (later `e164f25`), which allocates the same buffers.
- Before + code: the old source with 1,040 or 3,104 bytes of unused code linked in.
- Padding: one process keeps a block of 0, 48, 272, 1,040, 2,064, 3,088 and 70,000 bytes in turn, each time before it
  allocates a new KV cache. The blocks add up.

µs per decoded token: the median of 7 rounds, each round the median of 1,000 tokens (range over the rounds).

| Tokens held | Padding | Before | After | Before + 1,040 B code | Before + 3,104 B code |
|---|---|---|---|---|---|
| 64 | all seven | 161.0–161.8 | 160.3–161.5 | 158.9–159.7 | 159.0–159.5 |
| 128 | all seven | 220.7–223.4 | 219.9–222.9 | 217.6–220.2 | 217.0–220.3 |
| 256 | 0 | 343.0 (342.2–344.0) | **315.3** (313.1–320.1) | 337.3 (337.0–338.5) | 337.2 (336.8–339.7) |
| 256 | 48 to 3,088 | 343.4–346.4 | 342.8–345.0 | 337.6–339.1 | 336.9–338.5 |
| 256 | 70,000 | **322.0** (319.2–324.1) | 343.3 (342.9–344.2) | **300.4** (300.0–301.7) | **304.3** (303.4–305.5) |

In the rows that join several paddings, the range is that of their medians.

- The old source alone runs at 343 or 322 µs. Which one depends only on the padding.
- The rounds agree within about 2% at each padding, so repeating one layout hides the effect instead of averaging it out.
- Before and after are fast at different paddings. Measured at padding 0 alone, "after" is 8% faster; at 70,000 it is 7%
  slower. Neither is true of the code.
- Unused code moves most rows by 1–2%, and the fast row by up to 7%.
- Why a layout is fast is **not known**. No hardware counters were read.

## The shipped build, two Intel Xeon Platinum 8573C

Run 51787120167, jobs 160099727173 (A) and 160099727579 (B): the only two jobs that got an Intel CPU, so the only two
that measured. The run was cancelled once both had finished. Shipped release profile, symbols kept. 7 rounds at 7 paddings,
the order of the builds rotated. "Again" is the "before" binary run a second time under another name: its change is what two
equal programs differ by. Every cell is the median of 7 rounds, in µs per token.

**Qwen3-0.6B Q4_K_M**

| Tokens held | Padding | A: before | A: again | A: after | B: before | B: again | B: after |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 21645.6 | +0.3% | +0.2% | 21994.4 | +0.4% | +0.2% |
| 64 | 48 | 21925.5 | +0.9% | +0.5% | 22340.9 | +0.1% | +0.1% |
| 64 | 272 | 21937.1 | +0.6% | +0.3% | 22321.8 | +0.2% | +0.0% |
| 64 | 1,040 | 21983.5 | +0.4% | +0.1% | 22344.8 | −0.2% | +0.2% |
| 64 | 2,064 | 22016.0 | +0.1% | +0.3% | 22353.4 | −0.0% | +0.1% |
| 64 | 3,088 | 22029.0 | +0.4% | +0.0% | 22363.5 | +0.1% | −0.1% |
| 64 | 70,000 | 21971.4 | +0.3% | +0.2% | 22371.4 | −0.0% | +0.3% |
| 256 | 0 | 22710.8 | +0.5% | +0.2% | 23627.0 | +0.4% | +0.2% |
| 256 | 48 | 22948.2 | +0.9% | +0.3% | 24026.2 | −0.3% | −0.2% |
| 256 | 272 | 23025.7 | +0.4% | −0.3% | 24007.2 | −0.2% | +0.2% |
| 256 | 1,040 | 23164.8 | −0.1% | −0.9% | 24025.4 | −0.5% | +0.3% |
| 256 | 2,064 | 23045.3 | +0.3% | −0.2% | 23961.3 | −0.1% | −0.1% |
| 256 | 3,088 | 23010.5 | +0.3% | +0.2% | 23938.7 | +0.1% | +0.2% |
| 256 | 70,000 | 23070.4 | −0.2% | −0.4% | 24023.2 | −0.3% | +0.4% |
| 512 | 0 | 23800.8 | +0.6% | +0.0% | 24863.7 | +0.3% | +0.8% |
| 512 | 48 | 24083.2 | +0.6% | +0.1% | 25195.3 | +0.1% | +0.3% |
| 512 | 272 | 24080.2 | −0.2% | +0.0% | 25253.6 | −0.2% | −0.2% |
| 512 | 1,040 | 24186.9 | −0.0% | −0.3% | 25236.6 | −0.3% | +0.2% |
| 512 | 2,064 | 24279.5 | −0.4% | −0.6% | 25204.8 | +0.2% | +0.4% |
| 512 | 3,088 | 24124.5 | −0.3% | +0.0% | 25270.1 | −0.5% | +0.3% |
| 512 | 70,000 | 24126.7 | −0.1% | +0.4% | 25214.9 | +0.0% | +0.4% |

At these placements "after" is not slower: −0.9% to +0.8%, where the same binary differs from itself by −0.5% to +0.9%.

**The padding did not move this model's KV cache.** Its buffers are so large that malloc places them itself: 16 bytes into a
page at padding 0, and 48 bytes at each of the other six. These 42 cells therefore cover two placements, not seven. Padding
0 is up to 2.0% faster than the others for every build, but it is also always measured first in the process, and the
next run, on another CPU, shows that being first is an advantage by itself. In the toy, the padding did move the buffers.

**Toy model**

| Tokens held | Padding | A: before | A: again | A: after | B: before | B: again | B: after |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 176.5 | −12.4% | −9.7% | 178.8 | −11.7% | −6.5% |
| 64 | 48 | 178.2 | −12.7% | −10.4% | 180.0 | −11.8% | −8.4% |
| 64 | 272 | 179.7 | −13.2% | −12.1% | 178.9 | −10.9% | −6.3% |
| 64 | 1,040 | 177.3 | −10.7% | −7.8% | 181.0 | −10.7% | −7.7% |
| 64 | 2,064 | 179.6 | −11.4% | −10.8% | 181.4 | −10.1% | −8.1% |
| 64 | 3,088 | 177.5 | −14.2% | −9.6% | 179.6 | −11.6% | −7.5% |
| 64 | 70,000 | 180.5 | −14.3% | −10.2% | 178.3 | −11.6% | −5.2% |
| 128 | 0 | 219.1 | −8.0% | −6.6% | 223.6 | −9.0% | −7.7% |
| 128 | 48 | 218.0 | −6.5% | −6.1% | 226.4 | −9.6% | −8.1% |
| 128 | 272 | 223.8 | −10.8% | −7.4% | 223.3 | −8.7% | −7.3% |
| 128 | 1,040 | 224.8 | −9.1% | −9.9% | 226.2 | −9.0% | −6.4% |
| 128 | 2,064 | 224.5 | −8.0% | −7.0% | 222.2 | −6.7% | −4.2% |
| 128 | 3,088 | 219.0 | −7.5% | −6.8% | 219.7 | −5.9% | −6.2% |
| 128 | 70,000 | 216.7 | −5.1% | −4.6% | 222.3 | −7.7% | −4.0% |
| 256 | 0 | 308.6 | −3.8% | −4.1% | 315.8 | −6.6% | −3.8% |
| 256 | 48 | 310.6 | −3.1% | −6.2% | 315.9 | −4.5% | −5.3% |
| 256 | 272 | 310.0 | −5.4% | −6.6% | 310.7 | −5.9% | −3.3% |
| 256 | 1,040 | 300.6 | −3.3% | −0.6% | 304.3 | −5.5% | +0.3% |
| 256 | 2,064 | 311.9 | −1.4% | −4.9% | 310.7 | −3.6% | −1.7% |
| 256 | 3,088 | 310.3 | −4.3% | −6.4% | 313.4 | −3.8% | −3.6% |
| 256 | 70,000 | 301.0 | +0.3% | −1.4% | 307.3 | −3.0% | −3.2% |
| 512 | 0 | 481.4 | −1.2% | +0.6% | 488.2 | −2.3% | +0.5% |
| 512 | 48 | 485.5 | −0.2% | −4.8% | 490.7 | −0.1% | −2.9% |
| 512 | 272 | 477.8 | +0.7% | −1.7% | 485.7 | −1.4% | −0.1% |
| 512 | 1,040 | 486.1 | −2.0% | −1.0% | 480.0 | −1.7% | +0.1% |
| 512 | 2,064 | 489.4 | +0.6% | −3.1% | 488.5 | −0.1% | +0.1% |
| 512 | 3,088 | 489.2 | −0.3% | −2.7% | 497.1 | −0.8% | −2.7% |
| 512 | 70,000 | 478.3 | +2.2% | +1.1% | 489.8 | +0.4% | −0.7% |

The toy decides nothing here. A process is fast or slow for its whole life, at every padding, whichever build it runs. At
64 tokens, the median over the paddings for each of the 7 processes:

| Job | Build | Process 1 to 7 |
|---|---|---|
| A | before | 178, 183, 186, 156, 153, 154, 183 |
| A | again | 155, 175, 152, 179, 155, 182, 153 |
| A | after | 183, 160, 154, 176, 151, 166, 157 |
| B | before | 186, 157, 157, 188, 180, 158, 180 |
| B | again | 185, 189, 158, 155, 159, 160, 159 |
| B | after | 159, 177, 184, 176, 159, 167, 162 |

So a job has 7 independent samples per build, not 49, and "again" looks 10–14% faster than itself. A toy change of a few
percent, in either direction, is neither shown nor excluded. What makes a process slow is **not known**: hardware counters
could not be read on these VMs.

## Chosen placements, Intel Xeon 6975P-C

Run 51845848744, job 160287037593: the CPU model of the run that says yes. Qwen3-0.6B Q4_K_M, shipped release profile,
`1e91f16` against the same source with the sequence state. An allocator in the benchmark program puts every KV buffer at the
stated offset in its 4,096-byte page (the addresses were checked), the same for all builds. 14 processes for each build,
with the order of builds and of placements rotated. µs per token, median (range over the processes).

| Tokens held | Offset in the page | Before | Again | After | Again to before | After to before |
|---|---|---|---|---|---|---|
| 64 | 16 | 18845 (18157–19345) | 18921 (18322–19477) | 18848 (18323–19465) | +0.4% | 0.0% |
| 64 | 48 | 18731 (18395–19225) | 18791 (18399–19602) | 18751 (18446–19462) | +0.3% | +0.1% |
| 64 | 64 | 18700 (18331–19435) | 18968 (18496–19392) | 18728 (18364–19651) | +1.4% | +0.1% |
| 64 | 1,088 | 18700 (18245–19476) | 18960 (18315–19388) | 18879 (18233–19235) | +1.4% | +1.0% |
| 64 | 2,112 | 18781 (18270–19368) | 19081 (18312–19546) | 18876 (18212–19353) | +1.6% | +0.5% |
| 64 | 3,136 | 18835 (18213–19489) | 19088 (18155–19574) | 18887 (18483–19352) | +1.3% | +0.3% |
| 64 | each its own | 18825 (18139–19441) | 19184 (18218–19750) | 18907 (18380–19433) | +1.9% | +0.4% |
| 256 | 16 | 19545 (19050–20103) | 19698 (19046–20188) | 19538 (19131–20054) | +0.8% | 0.0% |
| 256 | 48 | 19512 (19033–19928) | 19578 (19080–20412) | 19670 (19136–20093) | +0.3% | +0.8% |
| 256 | 64 | 19848 (19051–20180) | 19707 (19152–20094) | 19467 (19213–20323) | −0.7% | −1.9% |
| 256 | 1,088 | 19700 (18990–20144) | 19767 (19021–20121) | 19556 (19021–19900) | +0.3% | −0.7% |
| 256 | 2,112 | 19500 (18935–20169) | 19783 (19172–20340) | 19677 (19056–19965) | +1.5% | +0.9% |
| 256 | 3,136 | 19563 (18923–20179) | 19580 (18975–20183) | 19576 (19214–20168) | +0.1% | +0.1% |
| 256 | each its own | 19535 (18960–20151) | 19632 (18956–20321) | 19512 (18990–20115) | +0.5% | −0.1% |
| 512 | 16 | 20488 (20092–21169) | 20566 (20080–21388) | 20576 (20065–21060) | +0.4% | +0.4% |
| 512 | 48 | 20429 (19975–20837) | 20590 (20047–21572) | 20509 (20001–21118) | +0.8% | +0.4% |
| 512 | 64 | 20470 (19945–21240) | 20690 (20182–21048) | 20578 (20124–21327) | +1.1% | +0.5% |
| 512 | 1,088 | 20351 (19912–21720) | 20789 (20078–21415) | 20507 (20085–20967) | +2.2% | +0.8% |
| 512 | 2,112 | 20428 (19931–21035) | 20774 (20096–21253) | 20489 (19892–21131) | +1.7% | +0.3% |
| 512 | 3,136 | 20505 (19841–21750) | 20742 (20107–21230) | 20672 (19848–21072) | +1.2% | +0.8% |
| 512 | each its own | 20505 (19767–21211) | 20533 (19809–21311) | 20442 (19810–21040) | +0.1% | −0.3% |

- No slowdown: "after" is −1.9% to +1.0%, and the same binary differs from itself by −0.7% to +2.2%. The ranges overlap in
  all 21 cells.
- The placement does not matter here: over all builds, the medians of the seven placements are within 1.0% of each other.
- The placement measured first in a process is 0.9% to 2.6% faster than the later ones, whichever it is. Why is not known.

## Aligning the KV cache

Not done: on the 6975P-C, no offset is better than another by more than 1.0%. Other CPU models were not measured this way,
and neither were huge pages.

## Method for comparing two versions

1. Decide on a real model. Use the toy only to look for changes above about 15%.
2. Build both in one job with the shipped profile and rotate the order, at least 7 processes for each build.
3. Run every version at several placements, in rotating order, and compare at the same placement. Print the buffers'
   addresses: a padding does not move a large buffer.
4. Run the old binary twice under two names. A change smaller than the difference between those two is not a change.
5. Report every cell and every run, the ones that disagree first.
