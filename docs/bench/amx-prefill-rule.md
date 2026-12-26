# When the AMX prefill kernels land (rule fixed before the run)

This was written before the first run of this build. `bench/paired-rule.mjs` holds the numbers and decides,
`bench/paired-run.mjs` does the runs, `.github/workflows/amx-rule.yml` starts them. All three were reviewed with it.

- **Builds, in one job:** AMX on (`bfi_amx`); the same binary with `BFI_AMX=0` (`bfi_off`); main before the change,
  8748f9183 (`bfi_base`); llama.cpp b13628; ik_llama.cpp 4b410dc.
- **Cells:** Qwen3-0.6B Q4_K_M and Q8_0, each at pp4, 8, 16, 17, 32, 64, 96, 127, 128, 129, 256 and 512, plus tg128
  timed as llama-bench does.
- **Rounds:** exactly 10, interleaved, the engine order reversed every other round. **Every round counts as measured.** No
  run is redone or dropped, whatever else the machine did. The other load before each run is printed per round for the
  reader and decides nothing. A file with more, fewer or repeated rounds is an error.

## The decision

- **Lands** if pp512 is faster with AMX on than off in at least 9 of 10 rounds with a median gain of 3 % or more, for
  both files, and nothing below loses.
- **Lost** if any cell is slower in at least 9 of 10 rounds with a median loss over 2 %: AMX on against off, or off
  against 8748f9183. Also lost if the AMX-on build crashes, fails or gives no number in any run. No second draw.
- **Undecided** otherwise. One second draw is allowed. If that does not land it either, AMX stays on its branch as
  "correct, speed not decided".
- **Invalid, no draw used:** the off build, the base or a rival fails, or a build did not run its kernels (AMX not active
  in `bfi_amx`, or active in `bfi_off`; each run reports it). The cause is fixed and named here before another run.
- **A job the runner kills before the decision is printed** is not a draw. It may be started again; its run id is
  recorded here.
- **Which host:** the first with AMX that passes the kernel tests decides, whatever CPU model it is. A failing test, or an
  AMX test that skips itself there, stops everything before any timing. A fix is a new commit, reviewed again.

## Reading the cells

- `bfi bench --pp N` reads N + 1 tokens in one call: its prompt is "The " N times, which ends in a token of its own.
  AMX starts at calls of 128 tokens. So pp127 is the 128-token call and the first on AMX, pp128 is 129 tokens, and pp4 to
  pp96 run the AVX-512 kernels in both builds. The report shows the tokens of each call. llama.cpp and ik_llama.cpp read N.
- The engine comparison's own pp512 (`bench/engines-bench.mjs`) plays no part here; that script is not run.
- **The 128-token entry stays fixed.** It was picked from the earlier build's figures below, so it is not moved and tried
  again if this run fails.
- **Public text** says "faster" only where the two ranges do not overlap. The landing rule is weaker than that.

## Runs

None yet.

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
