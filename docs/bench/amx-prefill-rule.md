# When the AMX prefill kernels land (rule fixed before the run)

This rule was committed with the code, before the first run of this build. `bench/paired-rule.mjs` applies it.

- **Builds:** one binary, AMX on against `BFI_AMX=0`, same job and host. llama.cpp and ik_llama.cpp run in the same job.
- **Cells:** Qwen3-0.6B Q4_K_M and Q8_0, each at pp4, 8, 16, 17, 32, 64, 96, 127, 128, 129, 256 and 512, plus tg128.
- **Rounds:** 10, interleaved. Values are compared round by round.
- **It lands if** pp512 is faster in at least 9 of 10 rounds with a median gain of 3 % or more, for both files, and
  no cell is slower in at least 9 of 10 rounds with a median loss over 2 %.
- **Runs:** the first run on a host with AMX decides, whatever CPU model it is. Kernel tests must pass there first. A second is allowed only if the first shows neither a landing nor
  a loss. If the second does not land it either, AMX stays on its branch as "correct, speed not decided".
- **The 128-token entry stays fixed.** Calls of fewer than 128 tokens use the AVX-512 VNNI kernels. That number was
  picked from the earlier build's figures below, so it is not moved and tried again if this run fails.
- **Public text** says "faster" only where the two ranges do not overlap. The landing rule is weaker than that.

## Background: the earlier build

Run 51896254393, Xeon 6973P-C, 2 threads, 10 rounds, median (min-max) tok/s. That build held its tiles between calls,
aligned its panels and used AMX at every length. It is a different build: these figures cannot accept this one.

| Cell | AMX off | AMX on | Ranges |
|---|---|---|---|
| Q4_K_M pp512 | 462.3 (455.1-464.7) | 525.9 (449.8-531.7) | overlap |
| Q8_0 pp512 | 512.1 (426.2-519.2) | 569.9 (468.8-578.6) | overlap |
| Q4_K_M pp128 | 522.1 (493.6-527.5) | 587.8 (559.6-606.0) | apart, faster |
| Q4_K_M pp8 | 195.6 (194.1-198.2) | 164.4 (150.7-167.5) | apart, slower |
| Q8_0 pp4 | 117.0 (109.7-117.8) | 107.6 (98.8-108.5) | apart, slower |
