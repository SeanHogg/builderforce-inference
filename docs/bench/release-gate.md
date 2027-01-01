# Matched-performance release gate

`bench/release-gate.mjs` decides whether a candidate build has a proven decode regression
against a baseline, from one `results.json` of `bench/engines-bench.mjs`. It is generic (any two
engine names) but is wired for one job: `cli-release.yml`'s `bench-gate` job, which calls
`bench-engines.yml` with `gate=true` to compare the release commit (`bfi_b`) against the previous
`bfi-v*` tag (`bfi_a`) before `publish` may run.

## The criterion

A regression is reported for a model only when **all** of these hold:

1. **Matched workloads.** Both engines come from the same `results.json`, which is one job on one
   runner: one thread count (`meta.threads`), one token workload (`meta.pp`/`meta.tg` = pp512 +
   tg128), and the model files pinned by SHA256 (`meta.models_sha256`, downloaded by HF revision
   and hash-checked in the workflow).
2. **Interleaved rounds.** Both engines have samples in the same round numbers — the bench
   alternates engine order every round, so neither build always runs first or last.
3. **Enough clean samples.** Each side has at least 3 clean samples (failed runs and runs
   excluded for other-machine load do not count; a short tg128 run's tg does not count).
4. **Median decode drop strictly over 5%.** `median(baseline) − median(candidate)` over
   `median(baseline)` is **strictly** greater than 0.05. Exactly 5% is not a regression.
5. **Separated ranges** (the chosen repeatability bar): the candidate's best sample is below the
   baseline's worst — `max(candidate) < min(baseline)`. This, not a wins-count like the paired
   AMX rule's 9/10, is the gate's non-noisy criterion: with separated ranges no re-ordering of
   the same measurements can flip the sign.

The decode metric is `tg128_lb` when both sides have it (two bfi builds: like-for-like, no
sampling in the timed window — see `tg-llama-bench-method.md`), else `tg128`. Prefill is
reported by the bench but is not gated.

The gate's status is the worst cell over all models, and only these block (non-zero exit):

| status | meaning | exit |
|---|---|---|
| `pass` | no model meets the regression bar | 0 |
| `no-baseline` | candidate and baseline are the same revision (first release) | 0 |
| `insufficient` | a side has fewer than 3 clean samples | 0 |
| `noisy` | a median drop over 5% with overlapping ranges | 0 |
| `regression` | a model meets every condition above | 1 |
| `invalid` | broken or mismatched evidence (missing file, engines not in the report, different rounds a side, unpinned models, non-positive median) | 2 |

`insufficient`, `noisy`, `invalid` and `no-baseline` are reported as themselves — never as a
regression. `noisy` and `insufficient` are warnings: the gate proves regressions, it does not
prove their absence from data that cannot speak. `invalid` fails closed (exit 2): a release gate
that cannot read its evidence must not wave a release through.

## How to run

Against any engines-bench `results.json` (e.g. a downloaded `engines-bench-<arch>` artifact):

```sh
node bench/release-gate.mjs --results bench-out/results.json --x bfi_b --y bfi_a --out bench-out
# exit 0 pass/no-baseline/noisy/insufficient, 1 regression, 2 invalid
```

Options: `--threshold 0.05` (the median-drop bar), `--min-samples 3` (defaults to the report's
`meta.min_samples`). Writes `gate.json` and `gate.md` next to the results when `--out` is given.

End to end, by hand: dispatch **Bench engines** with `bfi_a`/`bfi_b` and `gate=true` (off by
default). In the release it runs on its own: `cli-release.yml` resolves the previous `bfi-v*`
tag in the `tag` job (`git tag -l 'bfi-v*' --sort=-v:refname`, excluding the tag being released,
on a full checkout so the baseline commit always resolves), passes its commit as `bfi_a` and the
release commit as `bfi_b`, and `publish` needs the `bench-gate` job on both architectures. A dry
run runs the gate too, so the rehearsed path is the published one.

Tests: `node --test bench/release-gate.test.mjs` (boundaries around the 5% bar, 5% exact,
overlapping-range noise, failed/loaded rows, round mismatch, either engine order, no-baseline).
